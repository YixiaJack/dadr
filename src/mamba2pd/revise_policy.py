"""Learned keep / reject of revision redraws: the residual policy of the RL plan (docs/13, 2026-12-03).

Our revision (sampler._gibbs_sweep) keeps every redraw unless it adds a repeated 4-gram, so it also keeps redraws to
words of very low probability (in one Darwin example "excellent" at p ~ 0.5%). AcceptPolicy adds a learned correction:
for each proposal that differs from the current token it reads a few per-position numbers and gives the probability of
keeping it, logit = bias + mlp(features). The last layer starts at zero, so before training the greedy policy (keep if
logit > 0) is exactly the current rule; with sampling, bias 4 rejects ~2% at random, the exploration of the first
updates. PolicyHook is the `accept_fn` that _gibbs_sweep calls once per forward; in "sample" mode it records the
features and actions for REINFORCE (scripts/llada/rl_revise.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn

FEATURES = ("logp_new", "logp_old", "logp_gap", "entropy", "logp_top1", "new_is_top1", "old_is_top1", "sweep", "pass",
            "position")


class AcceptPolicy(nn.Module):
    def __init__(self, hidden: int = 32, bias: float = 4.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.register_buffer("bias", torch.tensor(float(bias)))

    def forward(self, f: torch.Tensor) -> torch.Tensor:          # [n, F] -> keep logits [n]
        return self.bias + self.net(f).squeeze(-1)


def candidate_features(x, pred, cand, logp, sweep: int, r: int, passes: int, offset, gen_len, sweeps: int = 4):
    """Features [n, F] of the positions in `cand` (rows of the batch) in FEATURES order, scaled to O(1)."""
    from mamba2pd.sampler import _entropy_rows
    rr, cc = cand.nonzero(as_tuple=True)
    lp = logp[rr, cc].float()                                      # [n, V], untempered log-probs of the forward
    new = lp.gather(1, pred[rr, cc][:, None])[:, 0].clamp(min=-30.0)
    old = lp.gather(1, x[rr, cc][:, None])[:, 0].clamp(min=-30.0)
    top = lp.max(dim=1)
    ent = _entropy_rows(lp)
    f = torch.stack([new / 10, old / 10, (new - old) / 10, ent / 5, top.values.clamp(min=-30.0) / 10,
                     (pred[rr, cc] == top.indices).float(), (x[rr, cc] == top.indices).float(),
                     torch.full_like(new, sweep / max(1, sweeps - 1)), torch.full_like(new, r / max(1, passes - 1)),
                     offset[rr, cc].float() / gen_len[rr].clamp(min=1).float()], dim=1)
    return rr, cc, f


class PolicyHook:
    """`accept_fn` for sampler._gibbs_sweep. mode "sample": Bernoulli actions, recorded per global row for the policy
    gradient; "greedy": keep if the logit > 0. gen_mask [N, L] is the whole batch's generated region."""

    def __init__(self, policy: AcceptPolicy, gen_mask: torch.Tensor, mode: str = "greedy", sweeps: int = 4,
                 generator: torch.Generator = None):
        self.policy, self.mode, self.sweeps, self.gen = policy, mode, sweeps, generator
        self.offset = gen_mask.long().cumsum(dim=1) - 1
        self.gen_len = gen_mask.long().sum(dim=1)
        self.rows, self.feats, self.actions = [], [], []
        self.n_cand = 0
        self.n_reject = 0

    def __call__(self, x, pred, cand, logp, sweep, r, passes, rows):
        rows = torch.as_tensor(list(rows), device=x.device)
        off = self.offset[rows.cpu()].to(x.device)
        gl = self.gen_len[rows.cpu()].to(x.device)
        rr, cc, f = candidate_features(x, pred, cand, logp, sweep, r, passes, off, gl, self.sweeps)
        with torch.no_grad():
            logit = self.policy(f.to(next(self.policy.parameters()).device)).to(x.device)
        if self.mode == "sample":
            u = torch.rand(logit.shape, generator=self.gen, device="cpu").to(x.device)
            act = u < torch.sigmoid(logit)
            self.rows.append(rows[rr].cpu())
            self.feats.append(f.cpu())
            self.actions.append(act.cpu())
        else:
            act = logit > 0
        keep = torch.zeros_like(cand)
        keep[rr, cc] = act
        self.n_cand += int(act.numel())
        self.n_reject += int((~act).sum().item())
        return keep

    def log_probs(self, n_rows: int):
        """Per-row sum and count of log pi(action | features) under the current policy (with grad)."""
        if not self.feats:
            z = torch.zeros(n_rows)
            return z, z
        rows = torch.cat(self.rows)
        f = torch.cat(self.feats).to(next(self.policy.parameters()).device)
        a = torch.cat(self.actions).float().to(f.device)
        logit = self.policy(f)
        lp = -nn.functional.binary_cross_entropy_with_logits(logit, a, reduction="none")
        s = torch.zeros(n_rows, device=f.device).index_add(0, rows.to(f.device), lp)
        n = torch.zeros(n_rows, device=f.device).index_add(0, rows.to(f.device), torch.ones_like(lp))
        return s, n

    def kl_to_init(self):
        """Mean KL(pi || pi_0) over the recorded decisions, pi_0 = Bernoulli(sigmoid(bias)) (the initial policy)."""
        if not self.feats:
            return torch.zeros(())
        f = torch.cat(self.feats).to(next(self.policy.parameters()).device)
        p = torch.sigmoid(self.policy(f)).clamp(1e-6, 1 - 1e-6)
        p0 = torch.sigmoid(self.policy.bias).clamp(1e-6, 1 - 1e-6)
        return (p * (p / p0).log() + (1 - p) * ((1 - p) / (1 - p0)).log()).mean()
