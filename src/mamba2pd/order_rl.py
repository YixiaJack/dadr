"""Learning the unmasking order and direct commit edits (docs/09-order-rl-plan.md): position features,
tractable policy log-probabilities, rewards, and the objectives of the plan's stages 2-4.

The decision at each denoising step is which masked positions to commit. The policy here is hierarchical and starts as
the best hand rule of docs/03 ("random order + interference budget", policy.InterferenceBudget):
  - the upper level draws the step's budget eps (log eps ~ Normal(mu(state), sigma)): how much predicted interference
    the step may spend, i.e. how many positions it can commit;
  - the lower level draws an order of the masked positions from a Plackett-Luce model over per-position scores
    s_i = f(features_i) (Gumbel-top-C sampling); with all scores equal this is the uniform random order;
  - the environment (the frozen denoiser, the sampler's token draws and the deterministic greedy acceptance of
    InterferenceBudget under eps) turns the order and eps into the commit set.
  - optionally, a third head reverses individual accept/defer decisions from that tuned proposal.
All sampled decisions have closed-form log-probabilities, so trajectories can be scored for policy gradients (GRPO with a KL
penalty to the reference policy), importance-weighted distribution matching (DPG) and preference pairs (DPO). The
reference policy is the hand rule: the uniform order and log eps ~ Normal(log eps_ref, sigma_ref).

The sampler runs under torch.no_grad(), so the policy RECORDS each step (features of every masked position, the drawn
order prefix, the drawn log eps, the global features, and optional direct commit edits) and `trajectory_logprob` recomputes the log-probability with
gradients afterwards.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
from torch import nn

from mamba2pd.policy import InterferenceBudget, Policy

FEATURE_NAMES = ("log_entropy", "top1", "dens8", "dens32", "log_gap_left", "log_gap_right", "progress", "rel_pos")
GLOBAL_NAMES = ("progress", "mean_log_entropy", "frac_low_entropy", "log_n_masked")
COMMIT_FEATURE_NAMES = FEATURE_NAMES + GLOBAL_NAMES + ("log_add", "log_total", "log_eps", "rule_accept", "rank_frac")


# ------------------------------------------------------------------------------------------------ features
def _window_density(masked_f: torch.Tensor, w: int) -> torch.Tensor:
    """[B, L] share of OTHER masked positions within +-w of each position (edges use the positions that exist)."""
    B, L = masked_f.shape
    cs = torch.cat([torch.zeros(B, 1, device=masked_f.device), masked_f.cumsum(1)], dim=1)
    idx = torch.arange(L, device=masked_f.device)
    lo, hi = (idx - w).clamp(min=0), (idx + w + 1).clamp(max=L)
    cnt = cs[:, hi] - cs[:, lo] - masked_f
    return cnt / (hi - lo - 1).clamp(min=1).float()


def _gaps(committed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, L] distance to the nearest committed position on the left / right (L + 1 when there is none)."""
    B, L = committed.shape
    idx = torch.arange(L, device=committed.device).expand(B, L)
    left_pos = torch.where(committed, idx, torch.full_like(idx, -L - 1)).cummax(dim=1).values
    gap_l = idx - left_pos
    right_pos = torch.where(committed, idx, torch.full_like(idx, 2 * L + 1)).flip(1).cummin(dim=1).values.flip(1)
    gap_r = right_pos - idx
    return gap_l.clamp(max=L + 1), gap_r.clamp(max=L + 1)


@torch.no_grad()
def position_features(logp: torch.Tensor, masked: torch.Tensor, prefix_len: int, temperature: float,
                      h_eps: float = 1e-4, full_masked: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position features [B, L, F] (FEATURE_NAMES; zeros at unmasked positions) and the tempered entropy [B, L].
    Entropy and top-1 probability are those of softmax(logp / T) over the full vocabulary (the same quantities the
    interference predictor of scripts/bench/order_probe.py was fitted on)."""
    B, L = masked.shape
    T = temperature if temperature > 0 else 1.0
    H = torch.zeros(B, L, dtype=torch.float32, device=logp.device)
    top1 = torch.zeros(B, L, dtype=torch.float32, device=logp.device)
    r, c = masked.nonzero(as_tuple=True)
    for s0 in range(0, r.numel(), 2048):
        rr, cc = r[s0 : s0 + 2048], c[s0 : s0 + 2048]
        lp = torch.log_softmax(logp[rr, cc].float() / T, dim=-1)
        H[rr, cc] = -(lp.exp() * lp).nan_to_num(0.0).sum(-1)
        top1[rr, cc] = lp.max(-1).values.exp()
    mf = masked.float()
    gen_len = max(L - int(prefix_len), 1)
    # Under block decoding `masked` is only the active window. Progress still describes
    # the whole continuation, so the budget head can distinguish early and late blocks.
    progress_mask = masked if full_masked is None else full_masked
    progress = (1.0 - progress_mask.float().sum(1) / gen_len).clamp(0, 1)[:, None].expand(B, L)
    gap_l, gap_r = _gaps(~masked)
    rel = ((torch.arange(L, device=logp.device).float() - prefix_len) / gen_len).clamp(0, 1)[None].expand(B, L)
    feats = torch.stack([torch.log(H + h_eps), top1, _window_density(mf, 8), _window_density(mf, 32),
                         torch.log1p(gap_l.float()), torch.log1p(gap_r.float()), progress, rel], dim=-1)
    return feats * masked[..., None], H


def global_features(feats_row: torch.Tensor, n_masked: int) -> torch.Tensor:
    """[G] state summary of one row from the features of its masked positions (GLOBAL_NAMES)."""
    lH = feats_row[:, 0]
    return torch.stack([feats_row[0, 6], lH.mean(), (lH < math.log(0.5)).float().mean(),
                        torch.tensor(math.log(max(n_masked, 1)), device=feats_row.device)])


# ------------------------------------------------------------------------------------------------ the policy network
class OrderPolicyNet(nn.Module):
    """Scores for order, log eps, and optionally rule-relative direct commit decisions. Order and budget
    start at the hand rule; the optional commit head starts at 4.7% exploratory flips."""

    def __init__(self, n_feat: int = len(FEATURE_NAMES), n_glob: int = len(GLOBAL_NAMES), hidden: int = 32,
                 eps_init: float = 1.0, log_eps_std: float = 0.3, learn_std: bool = False,
                 train_heads: str = "both", direct_commit: bool = False):
        super().__init__()
        if train_heads not in {"both", "budget", "order", "commit", "all"}:
            raise ValueError("train_heads must be both, budget, order, commit, or all")
        if train_heads in {"commit", "all"} and not direct_commit:
            raise ValueError("commit/all training requires direct_commit")
        if hidden < 1 or not math.isfinite(eps_init) or eps_init <= 0 or not math.isfinite(log_eps_std) or log_eps_std <= 0:
            raise ValueError("hidden, eps_init and log_eps_std must be positive and finite")
        self.pos = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.glob = nn.Sequential(nn.Linear(n_glob, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.commit = (nn.Sequential(nn.Linear(len(COMMIT_FEATURE_NAMES), hidden), nn.Tanh(), nn.Linear(hidden, 1))
                       if direct_commit else None)
        for head in (self.pos[-1], self.glob[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.glob[-1].bias.fill_(math.log(eps_init))
            if self.commit is not None:
                nn.init.zeros_(self.commit[-1].weight)
                nn.init.zeros_(self.commit[-1].bias)
                self.commit[-1].bias.fill_(-3.0)  # 4.7% rule flips during exploration; exact rule in deterministic eval
        self.log_std = nn.Parameter(torch.tensor(math.log(log_eps_std)), requires_grad=False)
        self.config = {"n_feat": n_feat, "n_glob": n_glob, "hidden": hidden, "eps_init": eps_init, "log_eps_std": log_eps_std,
                       "learn_std": learn_std, "train_heads": train_heads, "direct_commit": direct_commit}
        self.set_train_heads(train_heads)

    def set_train_heads(self, train_heads: str) -> None:
        """Select the trainable decisions, including when warm-starting a saved policy."""
        if train_heads not in {"both", "budget", "order", "commit", "all"}:
            raise ValueError("train_heads must be both, budget, order, commit, or all")
        if train_heads in {"commit", "all"} and self.commit is None:
            raise ValueError("commit/all training requires direct_commit")
        self.pos.requires_grad_(train_heads in {"both", "order", "all"})
        self.glob.requires_grad_(train_heads in {"both", "budget", "all"})
        if self.commit is not None:
            self.commit.requires_grad_(train_heads in {"commit", "all"})
        self.log_std.requires_grad_(self.config["learn_std"] and train_heads in {"both", "budget", "all"})
        self.config["train_heads"] = train_heads

    def scores(self, feats: torch.Tensor) -> torch.Tensor:
        return self.pos(feats).squeeze(-1)

    def eps_mean(self, gfeat: torch.Tensor) -> torch.Tensor:
        return self.glob(gfeat).squeeze(-1)

    def commit_logits(self, feats: torch.Tensor) -> torch.Tensor:
        if self.commit is None:
            raise ValueError("direct commit head is disabled")
        return self.commit(feats).squeeze(-1)


# ------------------------------------------------------------------------------------------------ records
@dataclass
class StepRecord:
    feats: torch.Tensor          # [n, F] features of every masked position of the row (CPU)
    order: torch.Tensor          # [C] indices into those n positions, in the drawn order (the Plackett-Luce prefix)
    log_eps: float               # the drawn log eps
    gfeat: torch.Tensor          # [G] global features
    n_commit: int                # positions the acceptance kept (informational)
    commit_feats: Optional[torch.Tensor] = None  # [decisions, F+G+5], rule-relative choices
    commit_flips: Optional[torch.Tensor] = None  # [decisions], 1 reverses the tuned rule


def pl_prefix_logprob(s: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """log P(order prefix) under Plackett-Luce with scores s [n]: sum_t s[o_t] - log sum_{j not yet drawn} exp(s_j)."""
    s64 = s.double()
    # Subtracting already drawn mass from a total loses the remaining mass when a trained policy
    # has sharp scores. Reverse logcumsumexp keeps the denominators and their gradients stable.
    remaining = torch.ones_like(s64, dtype=torch.bool)
    remaining[order] = False
    arranged = torch.cat([s64[order], s64[remaining]])
    lse = torch.logcumsumexp(arranged.flip(0), dim=0).flip(0)
    return (arranged[:order.numel()] - lse[:order.numel()]).sum()


def uniform_prefix_logprob(n: int, C: int) -> float:
    """log P(a given prefix of length C) under the uniform random order of n positions."""
    return -float(sum(math.log(n - t) for t in range(C)))


def normal_logprob(x: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    return -0.5 * ((x - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)


def trajectory_logprob(net: OrderPolicyNet, records: list[StepRecord], device="cpu") -> torch.Tensor:
    """log pi(trajectory) = sum over steps of the Plackett-Luce prefix log-prob and the log eps density, with gradients."""
    total = torch.zeros((), dtype=torch.float64, device=device)
    for rec in records:
        s = net.scores(rec.feats.to(device).float())
        total = total + pl_prefix_logprob(s, rec.order.to(device))
        mu = net.eps_mean(rec.gfeat.to(device).float())
        total = total + normal_logprob(torch.tensor(rec.log_eps, device=device), mu, net.log_std).double()
        if getattr(rec, "commit_feats", None) is not None:
            logits = net.commit_logits(rec.commit_feats.to(device).float())
            flips = rec.commit_flips.to(device).float()
            total = total - torch.nn.functional.binary_cross_entropy_with_logits(logits, flips, reduction="sum").double()
    return total


def reference_logprob(records: list[StepRecord], log_eps_ref: float, log_std_ref: float) -> float:
    """log pi_ref(trajectory) under the hand rule: the uniform order and log eps ~ Normal(log eps_ref, std_ref)."""
    out = 0.0
    for rec in records:
        out += uniform_prefix_logprob(int(rec.feats.shape[0]), int(rec.order.numel()))
        z = (rec.log_eps - log_eps_ref) / math.exp(log_std_ref)
        out += -0.5 * z * z - log_std_ref - 0.5 * math.log(2 * math.pi)
    return out


class StochasticOrderPolicy(Policy):
    """The policy of the module docstring as a sampler Policy. `records[b]` collects row b's StepRecords; `clear()` before
    each rollout. `sample_eps=False` uses mu (evaluation); the order is always drawn (an order policy is stochastic: at
    init it IS the random order), from `generator` (seed it for reproducible evaluation)."""

    needs_prev = False
    name = "order_rl"

    def __init__(self, net: OrderPolicyNet, interference: InterferenceBudget, prefix_len: int, cand: int = 64,
                 k_max: int = 64, sample_eps: bool = True, record: bool = True, generator: Optional[torch.Generator] = None,
                 sample_commit: bool = True):
        self.net, self.ib, self.prefix_len = net, interference, int(prefix_len)
        self.cand, self.k_max, self.sample_eps, self.record = int(cand), int(k_max), bool(sample_eps), bool(record)
        self.generator = generator or torch.Generator().manual_seed(0)
        self.sample_commit = bool(sample_commit)
        self.records: dict[int, list[StepRecord]] = {}
        self.direct_decisions = self.direct_flips = self.direct_adds = self.direct_defers = 0

    def direct_stats(self) -> dict:
        return {"decisions": self.direct_decisions, "flips": self.direct_flips,
                "flip_fraction": self.direct_flips / max(self.direct_decisions, 1),
                "extra_accepts": self.direct_adds, "deferred_rule_accepts": self.direct_defers}

    def clear(self) -> None:
        self.records = {}

    @torch.no_grad()
    def select(self, logp, x, masked, step, budget, **kw):
        B, L = masked.shape
        feats, H = position_features(logp, masked, self.prefix_len, self.ib._temperature(), self.ib.h_eps,
                                     full_masked=kw.get("full_masked"))
        out = torch.zeros_like(masked)
        dev = next(self.net.parameters()).device
        for b in range(B):
            idx = masked[b].nonzero(as_tuple=True)[0]
            n = int(idx.numel())
            if n == 0:
                continue
            f = feats[b, idx]
            s = self.net.scores(f.to(dev).float()).float().cpu()
            u = torch.rand(n, generator=self.generator).clamp(1e-12, 1 - 1e-12)
            C = min(self.cand, n)
            order = (s - torch.log(-torch.log(u))).argsort(descending=True)[:C]      # Gumbel-top-C = Plackett-Luce prefix
            g = global_features(f, n)
            mu = float(self.net.eps_mean(g.to(dev).float()))
            if self.sample_eps:
                z = float(torch.randn(1, generator=self.generator))
                log_eps = mu + z * float(self.net.log_std.exp())
            else:
                log_eps = mu
            pos = idx[order.to(idx.device)]
            I = self.ib.pair_interference(pos, H[b, pos]).cpu().numpy()
            acc = np.zeros(C)
            total, base_chosen, eps = 0.0, [], math.exp(log_eps)
            adds, totals, rule = [], [], []
            for ci in range(C):
                if len(base_chosen) >= self.k_max:
                    break
                add = float(acc[ci])
                rule_accept = not base_chosen or total + add <= eps
                adds.append(math.log1p(add))
                totals.append(math.log1p(total))
                rule.append(rule_accept)
                if rule_accept:
                    base_chosen.append(ci)
                    total += add
                    acc += I[:, ci]
            chosen = base_chosen
            decision_feats, decision_flips = [], []
            if self.net.commit is not None and len(rule) > 1:
                # One batched head call per row-step. The risk features describe the tuned rule's
                # proposal; overrides directly change its commit set without a GPU call per candidate.
                cand_order = order[:len(rule)]
                cf = torch.cat((f[cand_order].float().cpu(), g.float().cpu()[None].expand(len(rule), -1),
                                torch.tensor([[adds[j], totals[j], log_eps, float(rule[j]), j / max(C - 1, 1)]
                                              for j in range(len(rule))])), dim=-1)
                logits = self.net.commit_logits(cf[1:].to(dev)).float().cpu()
                flips = ((torch.rand(len(logits), generator=self.generator) < torch.sigmoid(logits))
                         if self.sample_commit else (logits > 0))
                chosen = [0]
                used = 0
                for j in range(1, len(rule)):
                    if len(chosen) >= self.k_max:
                        break
                    flip = bool(flips[j - 1])
                    used += 1
                    if rule[j] != flip:
                        chosen.append(j)
                    self.direct_decisions += 1
                    self.direct_flips += int(flip)
                    if flip:
                        self.direct_defers += int(rule[j])
                        self.direct_adds += int(not rule[j])
                if self.record and used:
                    decision_feats = cf[1:used + 1]
                    decision_flips = flips[:used].float()
            out[b, pos[chosen]] = True
            if self.record:
                self.records.setdefault(b, []).append(StepRecord(feats=f.float().cpu(), order=order.cpu(), log_eps=log_eps,
                                                                 gfeat=g.cpu(), n_commit=len(chosen),
                                                                 commit_feats=decision_feats if len(decision_feats) else None,
                                                                 commit_flips=decision_flips if len(decision_flips) else None))
        return out & masked


# ------------------------------------------------------------------------------------------------ rewards
@dataclass
class RewardConfig:
    c_step: float = 0.5          # penalty per (steps / target_steps)
    target_steps: float = 40.0
    c_ent: float = 1.0           # penalty per nat of unigram entropy below the reference
    c_rep: float = 10.0          # penalty per unit of rep-4 above the reference
    h_ref: Optional[float] = None
    rep_ref: Optional[float] = None


def rep4(ids: list) -> float:
    g = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return 1.0 - len(set(g)) / len(g) if g else 0.0


def unigram_entropy(ids: list) -> float:
    from collections import Counter
    c = Counter(ids)
    n = sum(c.values())
    return -sum(v / n * math.log(v / n) for v in c.values()) if n else 0.0


def eos_cut(ids: list, eos_id: Optional[int]) -> list:
    if eos_id is None or eos_id not in ids:
        return ids
    return ids[: ids.index(eos_id)]


def text_terms(tokens: torch.Tensor, prefix_len: int, eos_id: Optional[int]) -> tuple[list[list], list[float], list[float]]:
    conts = [eos_cut([int(t) for t in row[prefix_len:]], eos_id) for row in tokens.cpu()]
    return conts, [unigram_entropy(c) for c in conts], [rep4(c) for c in conts]


def combine_reward(loglik: torch.Tensor, steps: torch.Tensor, ent: torch.Tensor, rep: torch.Tensor, cfg: RewardConfig) -> torch.Tensor:
    """R = mean per-token log-likelihood under the AR scorer - c_step * steps / target - c_ent * relu(H_ref - H)
    - c_rep * relu(rep4 - rep_ref). The KL to the reference policy is added by the objective, not here."""
    r = loglik.double() - cfg.c_step * steps.double() / cfg.target_steps
    if cfg.h_ref is not None:
        r = r - cfg.c_ent * torch.relu(cfg.h_ref - ent.double())
    if cfg.rep_ref is not None:
        r = r - cfg.c_rep * torch.relu(rep.double() - cfg.rep_ref)
    return r


# ------------------------------------------------------------------------------------------------ objectives
def grpo_loss(logp: torch.Tensor, logp_ref: torch.Tensor, reward: torch.Tensor, groups: torch.Tensor, beta: float) -> tuple:
    """On-policy GRPO with a KL penalty in the reward: R' = R - beta (log pi - log pi_ref); advantage = R' standardised
    within each prompt's group; loss = -mean(A log pi). Returns (loss, stats)."""
    kl = (logp.detach() - logp_ref).double()
    r = reward.double() - beta * kl
    adv = torch.zeros_like(r)
    for g in groups.unique():
        m = groups == g
        rg = r[m]
        adv[m] = (rg - rg.mean()) / (rg.std(unbiased=False) + 1e-6) if int(m.sum()) > 1 else 0.0
    loss = -(adv.detach() * logp.double()).mean()
    return loss, {"kl": float(kl.mean()), "reward": float(reward.double().mean()), "reward_kl": float(r.mean())}


def dpg_loss(logp: torch.Tensor, logp_ref: torch.Tensor, reward: torch.Tensor, beta: float) -> tuple:
    """Distributional policy gradient (GDC / DPG, Khalifa et al. 2021): fit pi to p*(tau) ∝ pi_ref(tau) exp(R(tau) / beta)
    by forward KL, with self-normalised importance weights w ∝ p* / pi on the policy's own samples:
    loss = -sum_i w_i log pi(tau_i). Mass-covering, unlike the reverse KL of reward maximisation."""
    logw = (reward.double() / beta + logp_ref.double() - logp.detach().double())
    w = torch.softmax(logw, dim=0)
    ess = float(1.0 / (w ** 2).sum())
    loss = -(w.detach() * logp.double()).sum()
    return loss, {"ess": ess, "reward": float(reward.double().mean()), "kl": float((logp.detach() - logp_ref).double().mean())}


def dpo_loss(lp_w: torch.Tensor, lp_l: torch.Tensor, ref_w: torch.Tensor, ref_l: torch.Tensor, beta: float) -> torch.Tensor:
    """DPO on trajectory pairs (winner w, loser l): -log sigmoid(beta [(log pi - log ref)_w - (log pi - log ref)_l])."""
    z = beta * ((lp_w.double() - ref_w.double()) - (lp_l.double() - ref_l.double()))
    return -torch.nn.functional.logsigmoid(z).mean()


# ------------------------------------------------------------------------------------------------ checkpoints
def save_policy(path: str, net: OrderPolicyNet, ib: InterferenceBudget, extra: Optional[dict] = None) -> None:
    torch.save({"net": net.state_dict(), "net_config": net.config,
                "ib": {"coef": ib.coef, "bins": ib.bins, "h_eps": ib.h_eps, "k_max": ib.k_max, "cand": ib.cand},
                "extra": extra or {}}, path)


def load_policy(path: str, device="cpu") -> tuple[OrderPolicyNet, InterferenceBudget, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = OrderPolicyNet(**ck["net_config"])
    net.load_state_dict(ck["net"])
    i = ck["ib"]
    ib = InterferenceBudget(i["coef"], i["bins"], eps=1.0, priority="random", k_max=i["k_max"], cand=i["cand"], h_eps=i["h_eps"])
    return net.to(device), ib, ck.get("extra", {})


# ------------------------------------------------------------------------------------------------ stage 1: black-box search
class CMAES:
    """Minimal (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial, full covariance), ask / tell interface, minimisation."""

    def __init__(self, x0, sigma0: float, popsize: Optional[int] = None, seed: int = 0):
        n = len(x0)
        self.n, self.mean, self.sigma = n, np.asarray(x0, dtype=np.float64).copy(), float(sigma0)
        self.lam = int(popsize or 4 + int(3 * math.log(n)))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / float((self.w ** 2).sum())
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.B, self.D, self.C = np.eye(n), np.ones(n), np.eye(n)
        self.invsqrtC = np.eye(n)
        self.chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.rng = np.random.default_rng(seed)
        self.gen = 0

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.lam, self.n))
        return self.mean + self.sigma * (z * self.D) @ self.B.T

    def tell(self, X, f) -> None:
        X = np.asarray(X, dtype=np.float64)
        order = np.argsort(np.asarray(f, dtype=np.float64))
        Xs = X[order]
        old = self.mean.copy()
        self.mean = self.w @ Xs[: self.mu]
        y = (self.mean - old) / self.sigma
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.invsqrtC @ y)
        hsig = float(np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chiN < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        art = (Xs[: self.mu] - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (art.T * self.w) @ art)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        d2, B = np.linalg.eigh(self.C)
        self.D, self.B = np.sqrt(np.maximum(d2, 1e-20)), B
        self.invsqrtC = B @ np.diag(1 / self.D) @ B.T
        self.gen += 1


# ------------------------------------------------------------------------------------------------ rollouts and scoring
class ARScorer:
    """Per-row summed NLL and token count of the continuation (tokens after prefix_len, first EOS scored, the rest ignored)
    under an autoregressive LM (GPT-2 Large by default: mamba2pd.quality.Scorer, the Gen PPL convention). With `fake`
    (tests/fakemodel.FakeDenoiser) a stand-in: one nat per continuation token that differs from the fake's target."""

    def __init__(self, name: str = "gpt2-large", device: str = "cuda", batch_size: int = 16, fake=None,
                 context: str = "continuation", decode: Optional[Callable] = None):
        if context not in {"prompt", "continuation"}:
            raise ValueError("scorer context must be prompt or continuation")
        self.fake = fake
        self.context, self.decode = context, decode
        if fake is None:
            from mamba2pd.quality import Scorer
            self.scorer = Scorer(name, device=device, batch_size=batch_size)
            self.scorer._load()
            self.scorer.model.eval().requires_grad_(False)
            self.eos_id = int(self.scorer.tok.eos_token_id)
        else:
            self.eos_id = None

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor, prefix_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fake is not None:
            tgt = self.fake.target(tokens.shape[0])[:, prefix_len:]
            cont = tokens.cpu()[:, prefix_len:]
            nll = (cont != tgt).double().sum(1)
            return nll, torch.full_like(nll, float(cont.shape[1]))
        decode = self.decode or self.scorer.tok.batch_decode
        texts = decode(tokens[:, prefix_len:].cpu())
        if self.context == "prompt":
            return self._conditional_score(decode(tokens[:, :prefix_len].cpu()), texts)
        nll, n, _ = self.scorer.score(texts)
        return nll.double(), n.double()

    def _conditional_score(self, prompts: list[str], continuations: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Score only continuation tokens, with the prompt as context. Tokenize the two parts
        separately so the loss boundary is explicit even when the AR scorer uses another tokenizer.
        Stop at the first continuation EOS; EOS in the prompt must not mask continuation loss.
        Reject overflow rather than silently dropping generated tokens from the reward.
        """
        sc = self.scorer
        limit = min(sc.max_length, getattr(sc.model.config, "max_position_embeddings", sc.max_length))
        totals, counts = [], []
        for start in range(0, len(prompts), sc.bs):
            rows, boundaries = [], []
            for prompt, cont in zip(prompts[start:start + sc.bs], continuations[start:start + sc.bs]):
                pre = sc.tok(prompt, add_special_tokens=False)["input_ids"]
                gen = sc.tok(cont, add_special_tokens=False)["input_ids"]
                if self.eos_id in gen:
                    gen = gen[:gen.index(self.eos_id) + 1]
                # A BOS/EOS context lets an empty text prompt score its first generated token too.
                pre = pre or [self.eos_id]
                if len(pre) + len(gen) > limit:
                    raise ValueError(f"reward scorer context exceeds {limit} tokens; use a scorer with a longer context "
                                     "or shorten --length/--prefix-len")
                rows.append(pre + gen)
                boundaries.append(len(pre))
            width = max(map(len, rows))
            ids = torch.full((len(rows), width), self.eos_id, dtype=torch.long, device=sc.device)
            att = torch.zeros_like(ids)
            weights = torch.zeros_like(ids, dtype=torch.float32)
            for b, (row, boundary) in enumerate(zip(rows, boundaries)):
                ids[b, :len(row)] = torch.tensor(row, device=sc.device)
                att[b, :len(row)] = 1
                weights[b, boundary:len(row)] = 1
            logits = sc.model(ids, attention_mask=att).logits
            terms = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none")
            totals.append((terms * weights[:, 1:]).sum(1).cpu().double())
            counts.append(weights[:, 1:].sum(1).cpu().double())
        return torch.cat(totals), torch.cat(counts)


def decode_rows(forward, policy: Policy, x0: torch.Tensor, mask_index: int, budget: int, device, batch_size: int):
    """Decode the initial states x0 [N, L] in batches with `sample`; returns (tokens [N, L], steps [N]). A policy that
    records per row (StochasticOrderPolicy) is re-keyed to global row ids: records[b] -> rows of the whole call."""
    from mamba2pd.sampler import State, sample
    toks, steps = [], []
    merged: dict = {}
    for s0 in range(0, x0.shape[0], batch_size):
        xb = x0[s0 : s0 + batch_size].to(device)
        if hasattr(policy, "records"):
            policy.clear()
        res = sample(forward, policy, mask_index=mask_index, budget=budget, device=device, init=State(x=xb, step=0, budget=budget))
        toks.append(res.tokens.cpu())
        steps.append(res.nfe_per_row.cpu())
        if hasattr(policy, "records"):
            for b, recs in policy.records.items():
                merged[s0 + b] = recs
    if hasattr(policy, "records"):
        policy.records = merged
    return torch.cat(toks), torch.cat(steps)


def prompt_states(prompts: list, length: int, mask_index: int, repeat: int = 1) -> torch.Tensor:
    """[len(prompts) * repeat, L] initial states (each prompt repeated `repeat` times consecutively)."""
    rows = [p for p in prompts for _ in range(repeat)]
    x = torch.full((len(rows), length), mask_index, dtype=torch.long)
    for j, ids in enumerate(rows):
        x[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return x
