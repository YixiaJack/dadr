"""Commit policies: decide which masked positions to finalize at each denoising step.

A policy sees the denoiser's log-probabilities for the whole sequence and returns a boolean
commit mask. The sampler intersects it with the masked positions, guarantees progress (at least
one commit per sequence per step) and finalizes everything left at the last step of the budget.

Shapes: logp [B, L, V] (mask token already at -inf), x [B, L] token ids, masked [B, L] bool.
Keyword arguments the sampler passes to `select`: `aux` (dict of hidden states from forward hooks or
None), `prev` (the previous step's StepView or None), `generator` (torch.Generator for stochastic
wrappers), `conf` ([B, L] log-probability of the sampler's token proposal, the confidence to rank by)
and `pred` ([B, L] the proposals). With greedy decoding `conf` is the top-1 log-probability; with
sampled decoding it is the drawn token's. Policies that do not need them ignore them.

Families (docs/01 §3.5):
- reference samplers (controller-free): UniformSchedule (the fixed L/K schedule and the benchmark
  baseline), FixedRate (E_p: commit min(p, |M|) most confident per step, state-only; E_8 is the
  labelling expert), ConfidenceThreshold (Fast-dLLM), KLASS, RandomRate, Noisy (DART-style);
- the learned controller: ControllerPolicy;
- deployment wrapper: FloorPlusExtras (schedule floor ranked by controller score + capped extras,
  the released TraceLock's own decode-time rule);
- collection wrapper: Mixture (per-row per-step beta-mixture of an expert and a learner, DAgger);
- diagnostics: OraclePolicy (commits positions whose argmax equals a given target).
"""
from __future__ import annotations

import math
import weakref

import numpy as np
from typing import Optional

import torch


class Policy:
    name = "base"
    needs_prev = True
    """Does `select` read the previous step's `logp` / `aux` off `prev`?

    `sampler.sample` keeps the whole previous StepView alive only when something asks for it; on the
    real model that view pins a second [B, L, V] log-probability tensor (3.3 GB at B=16, L=1024,
    V=50257). The base class says True so an unknown policy keeps the old behaviour; every policy in
    this module that is Markov in the current state sets it to False."""

    def select(self, logp: torch.Tensor, x: torch.Tensor, masked: torch.Tensor, step: int, budget: int,
               *, aux=None, prev=None, generator=None) -> torch.Tensor:
        raise NotImplementedError

    def scores(self, logp: torch.Tensor, x: torch.Tensor, masked: torch.Tensor, step: int, budget: int,
               *, aux=None, prev=None, conf=None, **kw) -> torch.Tensor:
        """Per-position ranking score used by FloorPlusExtras; -inf on unmasked positions.
        Default: the proposal's log-probability (top-1 under greedy decoding), plus the sampler's rank noise."""
        r = kw.get("rank")
        return _confidence(logp, masked, r if r is not None else conf)


def _rank_of(kw: dict) -> Optional[torch.Tensor]:
    """The sampler's ranking score (`rank`: confidence plus optional MaskGIT noise), else its confidence."""
    r = kw.get("rank")
    return r if r is not None else kw.get("conf")


def _confidence(logp: torch.Tensor, masked: torch.Tensor, conf: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Log-probability of the proposal per position (`conf` from the sampler; the top-1 log-probability
    when it is not given); unmasked positions get -inf so they never rank."""
    base = conf if conf is not None else logp.max(dim=-1).values
    return base.masked_fill(~masked, float("-inf"))


def _top_k_per_row(score: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Boolean mask selecting, in each row, the k[row] highest scores (k may differ per row).
    Ties are broken by position through the stable argsort, so the result is deterministic."""
    order = score.argsort(dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(score.shape[1], device=score.device).expand_as(order))
    return rank < k.unsqueeze(1)


def steps_left_of(step, budget, device=None):
    """Steps left in the budget: an int for the batched sampler (one step counter per call) or a [B]
    float tensor when `step` / `budget` are per-row tensors (the continuous sampler, where rows admitted
    at different times sit in one batch). Never below 1."""
    if torch.is_tensor(step) or torch.is_tensor(budget):
        b = torch.as_tensor(budget, device=device, dtype=torch.float32)
        st = torch.as_tensor(step, device=device, dtype=torch.float32)
        return (b - st).clamp(min=1)
    return max(int(budget) - int(step), 1)


def same_step(a, b) -> bool:
    """Equality for step / budget keys that may be ints or per-row tensors (tensors compare by identity:
    the sampler hands the same tensor object to every policy call of one step)."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return a is b
    return a == b


def floor_count(masked: torch.Tensor, step, budget) -> torch.Tensor:
    """The uniform schedule's per-row commit count: spread the remaining masks over the remaining steps."""
    remaining = masked.sum(dim=1)
    steps_left = steps_left_of(step, budget, masked.device)
    return torch.ceil(remaining.float() / steps_left).long()


class UniformSchedule(Policy):
    """Baseline: spread the remaining masked positions evenly over the remaining steps and commit
    the most confident ones. With budget K and length L this is the fixed L/K tokens-per-step sampler
    of the DiffuMamba paper, ordered by confidence (LLaDA-style low-confidence remasking)."""

    name = "uniform"
    needs_prev = False

    def select(self, logp, x, masked, step, budget, **kw):
        _no_spread_under_blocks("UniformSchedule")
        conf = _confidence(logp, masked, _rank_of(kw))
        return _top_k_per_row(conf, floor_count(masked, step, budget)) & masked


class FixedRate(Policy):
    """E_p: commit the min(p, |M|) most confident masked positions with their argmax, every step,
    regardless of the budget. State-only (Markov), deterministic, so resuming it from any state of its
    own trajectory reproduces the rest of that trajectory; this is the labelling expert of docs/01 §3.5
    (p = 8).

    `expert.expert_budget` runs it at exactly budget = ceil(max|M| / p), so the sampler's last-step
    dump DOES fire on the final step of every expert continuation and every recovery tail. That is not
    a defect and the tokens are unchanged: at step ceil(|M|/p) - 1 every row has at most p masks left,
    so committing all of them is precisely what this policy would have selected. Only the bookkeeping
    differs -- those records carry `forced = True` and `policy_ran = False`, which is why a pure expert
    member shows a nonzero `fl_forced` and a `forced_frac` of about p / |M_0|. Raising the budget by
    one to avoid the dump would buy nothing and cost one wasted forward per continuation, on the
    NFE-dominant path."""

    needs_prev = False

    def __init__(self, p: int = 8):
        self.p = int(p)
        self.name = f"fixed{self.p}"

    def select(self, logp, x, masked, step, budget, **kw):
        conf = _confidence(logp, masked, _rank_of(kw))
        k = masked.sum(dim=1).clamp(max=self.p)
        return _top_k_per_row(conf, k) & masked


class BisectionOrder(Policy):
    """Bisection order (the bisection samplers of arXiv 2606.22976; a deterministic dilated order): commit, every pass,
    the min(p, |M|) masked positions with the smallest bit-reversed absolute index, i.e. the midpoint of the sequence
    first, then the quarter points, then the eighth points, ... so each pass's positions are spread as evenly as the
    already written ones allow. Independent of the model's outputs."""

    needs_prev = False

    def __init__(self, p: int = 8):
        self.p = int(p)
        self.name = f"bisect{self.p}"
        self._key = None

    def _keys(self, L: int, device) -> torch.Tensor:
        if self._key is None or self._key.numel() != L or self._key.device != torch.device(device):
            nbits = max(1, (L - 1).bit_length())
            idx = torch.arange(L)
            rev = torch.zeros(L, dtype=torch.long)
            for b in range(nbits):
                rev |= ((idx >> b) & 1) << (nbits - 1 - b)
            self._key = rev.to(device)
        return self._key

    def select(self, logp, x, masked, step, budget, **kw):
        key = self._keys(masked.shape[1], masked.device).float()
        score = (-key).unsqueeze(0).expand_as(masked).masked_fill(~masked, float("-inf"))
        k = masked.sum(dim=1).clamp(max=self.p)
        return _top_k_per_row(score, k) & masked

    def scores(self, logp, x, masked, step, budget, **kw):
        key = self._keys(masked.shape[1], masked.device).float()
        return (-key).unsqueeze(0).expand_as(masked).masked_fill(~masked, float("-inf"))


def expert_budget(masked: torch.Tensor, p: int) -> int:
    """Number of steps FixedRate(p) needs to finish the most-masked row of the batch; under block-wise decoding the sum
    over the blocks of ceil(masked in the block / p) (a block's last step commits fewer than p)."""
    if not masked.any():
        return 0
    from mamba2pd.sampler import sampling_config
    cfg = sampling_config()
    G = int(cfg.get("block_len", 0))
    if cfg.get("block_mode", "off") == "off" or G <= 0:
        return int(math.ceil(int(masked.sum(dim=1).max().item()) / p))
    o = int(cfg.get("block_origin", 0))
    L = masked.shape[1]
    best = 0
    for row in masked:
        steps = int(math.ceil(int(row[:o].sum()) / p)) if o > 0 else 0
        for s0 in range(o, L, G):
            steps += int(math.ceil(int(row[s0 : s0 + G].sum()) / p))
        best = max(best, steps)
    return best


def _no_spread_under_blocks(what: str) -> None:
    from mamba2pd.sampler import sampling_config
    if sampling_config().get("block_mode", "off") != "off":
        raise ValueError(f"{what} spreads the remaining positions over the whole budget, which starves block-wise decoding; "
                         "use --floor-mode rate / a fixed rate with --block-mode")


class ConfidenceThreshold(Policy):
    """Fast-dLLM rule: commit every masked position whose top-1 probability exceeds tau.
    The sampler's progress guarantee covers steps where nothing passes."""

    name = "threshold"
    needs_prev = False

    def __init__(self, tau: float = 0.9):
        self.tau = tau

    def select(self, logp, x, masked, step, budget, **kw):
        conf = _confidence(logp, masked, kw.get("conf"))
        return (conf > math.log(self.tau)) & masked

    def scores(self, logp, x, masked, step, budget, **kw):
        """Ranked by the proposal's own confidence (not the sampler's rank noise), so a cap keeps the most confident."""
        return _confidence(logp, masked, kw.get("conf"))


class EntropyBounded(Policy):
    """EB-Sampler-style rule (Ben-Hamu et al. 2025, entropy-bounded unmasking): order the masked positions by the
    entropy of their predictive distribution (lowest first) and commit the longest prefix whose cumulative entropy
    stays <= gamma (nats), at least one position. Used here as the extra-lock rule on top of the schedule floor
    (FloorPlusExtras), i.e. the training-free counterpart of the learned controller under the same deployment rule."""

    name = "entropy_bounded"
    needs_prev = False

    def __init__(self, gamma: float = 1.0):
        self.gamma = float(gamma)
        self.name = f"entropy_bounded(gamma={self.gamma:g})"

    def _entropy(self, logp, masked):
        from mamba2pd.features import _local_stats   # lazy: features imports this module's neighbours
        local, _top1 = _local_stats(logp, masked)
        return local[..., 2]

    def select(self, logp, x, masked, step, budget, **kw):
        ent = self._entropy(logp, masked).masked_fill(~masked, float("inf"))
        order = ent.argsort(dim=1, stable=True)
        cum = ent.gather(1, order).cumsum(dim=1)
        take_sorted = (cum <= self.gamma) & torch.isfinite(cum)
        take_sorted[:, 0] = take_sorted[:, 0] | masked.any(dim=1)      # at least one per unfinished row
        take = torch.zeros_like(masked).scatter(1, order, take_sorted)
        return take & masked

    def scores(self, logp, x, masked, step, budget, **kw):
        return (-self._entropy(logp, masked)).masked_fill(~masked, float("-inf"))


class EntropyThreshold(EntropyBounded):
    """Per-position entropy threshold: commit every masked position whose predictive entropy is below eta (nats), and
    at least the lowest-entropy one. This is the rule dParallel's code runs as "threshold" (arXiv 2509.26488;
    LLaDA/generate.py get_transfer_index_entropy, eta 0.5 for GSM8K), unlike EB's cap on the step's summed entropy."""

    name = "entropy_threshold"

    def __init__(self, eta: float = 0.5):
        self.eta = float(eta)
        self.name = f"entropy_threshold(eta={self.eta:g})"

    def select(self, logp, x, masked, step, budget, **kw):
        ent = self._entropy(logp, masked).masked_fill(~masked, float("inf"))
        take = (ent < self.eta) & masked
        first = ent.argmin(dim=1, keepdim=True)
        take = take | (torch.zeros_like(masked).scatter(1, first, True) & masked.any(dim=1, keepdim=True))
        return take & masked


class InterferenceBudget(Policy):
    """Commit greedily in a priority order while the PREDICTED interference among the positions committed in the same
    step stays within a budget (docs/03 "Unmasking order"; the professor's surrogates for "commit as the slow reference
    decoder would"). Committing several positions in one step draws them from their marginals; the error against
    committing them one at a time is their dependence, which scripts/bench/order_probe.py measures as
    D(i -> j) = E KL(p_j | x_i || p_j) and fits as
        log D(i, j) = c0 + w[distance bin of |i - j|] + a log(H_i + eps) + b log(H_j + eps)
    (the probe's "distance+entropies" model; H = entropy of the tempered distribution). The predicted interference of a
    pair is D(i, j) + D(j, i); a candidate is accepted when the running total plus its interference with the positions
    already accepted stays <= eps, and the first `k_min` candidates are always accepted (progress; the sampler also
    guarantees one). `k_max` caps a step.

    priority (the order candidates are offered in):
      "random": the sampler's own rank (random order under a large --rank-noise): surrogate (a) alone, "commit what does
                not disturb the rest", with no preference of its own;
      "hard":   highest entropy first, i.e. highest information gain (the probe: IG grows with H): with eps = inf and
                k_min = k_max = k the pure surrogate (b), with a finite eps the combination (c), gain while the jointly
                committed positions stay nearly independent;
      "easy":   lowest entropy first (EB-sampler-like, with the pairwise term).
      "low_cost": lowest predicted outgoing interference to all other currently masked positions first;
                this directly tests whether a cheap commit order helps generation.
    The selection never looks at the drawn tokens, only at the distributions (no LCR bias); the sampler commits the draws."""

    needs_prev = False

    def __init__(self, coef, bins, eps: float = 0.5, priority: str = "random", k_min: int = 1, k_max: int = 64,
                 cand: int = 128, h_eps: float = 1e-4, temperature: Optional[float] = None):
        if priority not in ("random", "hard", "easy", "low_cost"):
            raise ValueError("priority must be 'random', 'hard', 'easy' or 'low_cost'")
        self.coef = [float(c) for c in coef]            # intercept, one weight per distance bin, a, b
        self.bins = [(int(lo), int(hi)) for lo, hi in bins]
        if len(self.coef) != 1 + len(self.bins) + 2:
            raise ValueError(f"coef has {len(self.coef)} entries, expected 1 + {len(self.bins)} bins + 2 entropy weights")
        self.eps, self.priority, self.k_min, self.k_max, self.cand = float(eps), priority, int(k_min), int(k_max), int(cand)
        self.h_eps, self.temperature = float(h_eps), temperature
        self.name = f"interference({priority},eps={self.eps:g},k={self.k_min}-{self.k_max})"
        self.last_counts: Optional[torch.Tensor] = None

    @classmethod
    def from_probe(cls, path: str, model: str = "distance+entropies", **kw) -> "InterferenceBudget":
        import json
        with open(path) as fh:
            d = json.load(fh)
        return cls(d["pair_model"][model], d["pair_model_features"]["distance_bins"], h_eps=d["pair_model_features"]["eps"], **kw)

    def _temperature(self) -> float:
        if self.temperature is not None:
            return float(self.temperature)
        from mamba2pd.sampler import sampling_config   # lazy: sampler imports this module
        t = float(sampling_config().get("temperature", 0.0))
        return t if t > 0 else 1.0

    def entropy(self, logp: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """[B, L] entropy of softmax(logp / T) over the full vocabulary at masked positions (0 elsewhere), in chunks."""
        T = self._temperature()
        H = torch.zeros(masked.shape, dtype=torch.float32, device=logp.device)
        r, c = masked.nonzero(as_tuple=True)
        for s0 in range(0, r.numel(), 2048):
            rr, cc = r[s0 : s0 + 2048], c[s0 : s0 + 2048]
            lp = torch.log_softmax(logp[rr, cc].float() / T, dim=-1)
            H[rr, cc] = -(lp.exp() * lp).nan_to_num(0.0).sum(-1)
        return H

    def _bin_weight(self, dist: torch.Tensor) -> torch.Tensor:
        w = torch.zeros(dist.shape, dtype=torch.float32, device=dist.device)
        for k, (lo, hi) in enumerate(self.bins):
            w = torch.where((dist >= lo) & (dist <= hi), torch.full_like(w, self.coef[1 + k]), w)
        return w

    def pair_interference(self, pos: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """[n, n] predicted D(i, j) + D(j, i) for positions `pos` [n] with entropies `H` [n]; 0 on the diagonal."""
        a, b = self.coef[-2], self.coef[-1]
        lh = torch.log(H.float() + self.h_eps)
        dist = (pos[:, None] - pos[None, :]).abs()
        logd = self.coef[0] + self._bin_weight(dist) + a * lh[:, None] + b * lh[None, :]
        D = torch.exp(logd)
        I = D + D.T
        I.fill_diagonal_(0.0)
        return I

    def outgoing_cost(self, H: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """Predicted sum of D(i -> j) over every other masked j, for each position i.

        The fitted model factorizes into an entropy term for i and a distance-binned
        weighted sum of entropy terms for j. Prefix sums compute all costs in O(B L bins)
        without materializing an L x L matrix.
        """
        B, L = masked.shape
        a, b = self.coef[-2:]
        v = (H.float() + self.h_eps).pow(b) * masked.float()
        prefix = torch.nn.functional.pad(v.cumsum(dim=1), (1, 0))
        pos = torch.arange(L, device=H.device)
        # Unlisted distance ranges have zero log weight in _bin_weight (weight 1).
        total = prefix[:, -1:] - v
        for k, (lo, hi) in enumerate(self.bins):
            left_lo = (pos - hi).clamp(0, L)
            left_hi = (pos - lo + 1).clamp(0, L)
            right_lo = (pos + lo).clamp(0, L)
            right_hi = (pos + hi + 1).clamp(0, L)
            neighbors = (prefix[:, left_hi] - prefix[:, left_lo] +
                         prefix[:, right_hi] - prefix[:, right_lo])
            total += (math.exp(self.coef[1 + k]) - 1.0) * neighbors
        cost = math.exp(self.coef[0]) * (H.float() + self.h_eps).pow(a) * total.clamp_min(0.0)
        return cost.masked_fill(~masked, float("inf"))

    def select(self, logp, x, masked, step, budget, **kw):
        B, L = masked.shape
        H = self.entropy(logp, masked)
        if self.priority == "random":
            prio = _confidence(logp, masked, _rank_of(kw))
        elif self.priority == "hard":
            prio = H.masked_fill(~masked, float("-inf"))
        elif self.priority == "low_cost":
            full_masked = kw.get("full_masked")
            cost_mask = masked if full_masked is None else full_masked
            cost_H = H if full_masked is None else self.entropy(logp, cost_mask)
            prio = (-self.outgoing_cost(cost_H, cost_mask)).masked_fill(~masked, float("-inf"))
        else:
            prio = (-H).masked_fill(~masked, float("-inf"))
        out = torch.zeros_like(masked)
        counts = torch.zeros(B, dtype=torch.long)
        for row in range(B):
            n_m = int(masked[row].sum())
            if n_m == 0:
                continue
            C = min(self.cand, n_m)
            order = prio[row].argsort(descending=True, stable=True)[:C]
            I = self.pair_interference(order, H[row, order]).cpu().numpy()
            acc = np.zeros(C)                            # interference of each candidate with the accepted ones
            total, chosen = 0.0, []
            for ci in range(C):
                if len(chosen) >= self.k_max:
                    break
                add = float(acc[ci])
                if len(chosen) < self.k_min or total + add <= self.eps:
                    chosen.append(ci)
                    total += add
                    acc += I[:, ci]
            out[row, order[chosen]] = True
            counts[row] = len(chosen)
        self.last_counts = counts
        return out & masked

    def scores(self, logp, x, masked, step, budget, **kw):
        H = self.entropy(logp, masked)
        if self.priority == "low_cost":
            full_masked = kw.get("full_masked")
            cost_mask = masked if full_masked is None else full_masked
            cost_H = H if full_masked is None else self.entropy(logp, cost_mask)
            return (-self.outgoing_cost(cost_H, cost_mask)).masked_fill(~masked, float("-inf"))
        return (H if self.priority == "hard" else -H).masked_fill(~masked, float("-inf"))


def repeat_flags(x: np.ndarray, masked: np.ndarray, pred: np.ndarray, n: int, start: int) -> np.ndarray:
    """[L] bool: masked positions i >= start whose proposal pred[i] would complete an n-gram (the other n - 1
    tokens of the window committed, the window inside [start, L)) that already occurs among the fully committed
    n-grams of [start, L). Exact: n-grams are packed into one int64 (needs vocab ** n < 2 ** 63, true for GPT-2 and n <= 4)."""
    L = x.shape[0]
    flags = np.zeros(L, dtype=bool)
    if L - start < n:
        return flags
    committed = ~masked
    # renumber the ids of this row (committed tokens and proposals) to 0..u-1: equality is unchanged and the packing
    # below stays exact for any vocabulary (LLaDA's 126k ids would overflow int64 at n = 4 otherwise)
    _, inv = np.unique(np.concatenate([np.where(committed, x, 0).astype(np.int64), pred.astype(np.int64)]), return_inverse=True)
    tok, pred = inv[:L].astype(np.int64), inv[L:].astype(np.int64)
    base = int(inv.max(initial=0)) + 1
    if base ** n >= 2 ** 63:
        raise ValueError("too many distinct ids in one row for exact n-gram packing")
    starts = np.arange(start, L - n + 1)
    if not len(starts):
        return flags
    win = starts[:, None] + np.arange(n)[None, :]              # [S, n] window positions
    full = committed[win].all(1)
    weights = base ** np.arange(n - 1, -1, -1, dtype=np.int64)  # big-endian packing
    seen = (tok[win] * weights).sum(1)[full]
    if not len(seen):
        return flags
    seen = np.unique(seen)
    n_masked = (~committed[win]).sum(1)
    cand = n_masked == 1                                        # windows with exactly one masked slot
    if not cand.any():
        return flags
    w, wpos = win[cand], np.argmax(~committed[win[cand]], axis=1)
    hole = w[np.arange(len(w)), wpos]                           # the masked position of each window
    tok_c = tok[w].copy()
    tok_c[np.arange(len(w)), wpos] = pred[hole].astype(np.int64)
    hit = np.isin((tok_c * weights).sum(1), seen)
    flags[hole[hit]] = True
    return flags & masked


class AcceptanceCostRate(InterferenceBudget):
    """Commit exactly p positions per pass, using the fitted *within-pass* pair cost.

    Random: take the first p positions of a fresh random permutation. Greedy: take the
    first position of that same permutation, then repeatedly add the remaining position
    with the smallest incremental acceptance cost to the positions already selected.
    Soft (2026-11-20 follow-up): the same, but each later position is drawn with probability
    proportional to (incremental cost + 1e-12) ** (-1 / pos_temp), a position temperature in the
    sense of "A Tale of Two Temperatures" (arXiv 2604.09921): pos_temp -> 0 is greedy, large
    pos_temp approaches random. It tests whether the greedy rule's extra repetition comes from
    always taking the cheapest (lowest-entropy) positions.
    There is no interference threshold or global outgoing-cost score in any arm.

    schedule sets how many positions a pass commits. "flat": min(p, masked). "power": the
    committed fraction of the `span`-token continuation after pass t of K is (t / K) ** gamma, so
    gamma > 1 commits few positions early and more late (the random sequential adsorption view,
    arXiv 2611.07845: dependence error concentrates in the early passes), gamma < 1 the reverse,
    gamma = 1 is the uniform rate. It reads the per-row passes left from step / budget, so it works
    with the continuous sampler; the sampler's last pass commits whatever is left.

    rep_defer = n > 0 (2026-11-20 round 3): a masked position whose current proposal would complete an
    n-gram that already occurs among the committed tokens of the continuation (the last `span` positions),
    with the other n - 1 tokens of that window already committed, is taken only after every other
    position of the row (first pick, greedy, soft and random alike). The token is not changed or banned:
    the position stays masked and is proposed again from the next pass's context, and the last pass
    still commits it. It targets the extra within-sample repetition of the greedy rule.
    """

    def __init__(self, coef, bins, p: int = 10, selection: str = "greedy", h_eps: float = 1e-4,
                 temperature: Optional[float] = None, pos_temp: float = 1.0, schedule: str = "flat",
                 gamma: float = 1.0, span: int = 0, rep_defer: int = 0):
        if selection not in ("random", "greedy", "soft", "anti"):
            raise ValueError("selection must be 'random', 'greedy', 'soft' or 'anti'")
        if p < 1:
            raise ValueError("p must be positive")
        if schedule not in ("flat", "power"):
            raise ValueError("schedule must be 'flat' or 'power'")
        if schedule == "power" and (span < 1 or gamma <= 0):
            raise ValueError("schedule 'power' needs span >= 1 (the continuation length) and gamma > 0")
        if selection == "soft" and pos_temp <= 0:
            raise ValueError("pos_temp must be positive (use selection 'greedy' for the limit pos_temp -> 0)")
        if rep_defer < 0 or rep_defer == 1 or rep_defer > 4:
            raise ValueError("rep_defer must be 0 (off) or an n-gram order 2..4")
        if rep_defer and span < 1:
            raise ValueError("rep_defer needs span >= 1 (the continuation length)")
        super().__init__(coef, bins, eps=float("inf"), priority="random", k_min=1, k_max=p,
                         cand=p, h_eps=h_eps, temperature=temperature)
        self.p, self.selection = int(p), selection
        self.pos_temp, self.schedule, self.gamma, self.span = float(pos_temp), schedule, float(gamma), int(span)
        extra = f",T_pos={self.pos_temp:g}" if selection == "soft" else ""
        extra += f",power{self.gamma:g}" if schedule == "power" else ""
        self.rep_defer = int(rep_defer)
        extra += f",rd{self.rep_defer}" if self.rep_defer else ""
        self.name = f"acceptance_cost({selection},p={p}{extra})"
        self.deferred_total = 0
        self.last_order: list[list[int]] = []
        self.last_incremental_costs: list[list[float]] = []

    def counts(self, masked: torch.Tensor, step, budget, count_span: Optional[int] = None) -> list[int]:
        """Positions to commit in each row this pass (at least 1 while a row has masks). `count_span` replaces `span` in
        the power schedule (the sampler's staged decoding passes the stage length; rep_defer keeps using `span`)."""
        n = masked.sum(dim=1).tolist()
        span = int(count_span) if count_span else self.span
        if self.schedule == "flat":
            return [min(self.p, int(m)) for m in n]
        left = steps_left_of(step, budget, masked.device)
        K = torch.as_tensor(budget, dtype=torch.float32).expand(masked.shape[0]) if not torch.is_tensor(budget) \
            else budget.float().cpu()
        left = torch.as_tensor(left, dtype=torch.float32).expand(masked.shape[0]) if not torch.is_tensor(left) \
            else left.float().cpu()
        out = []
        for row, m in enumerate(n):
            m, k_tot, s = int(m), float(K[row]), float(left[row])
            if m == 0:
                out.append(0)
                continue
            done_next = min(1.0, max(0.0, (k_tot - s + 1.0) / k_tot)) ** self.gamma
            target_left = int(math.floor(span * (1.0 - done_next) + 1e-9))
            out.append(m if s <= 1 else max(1, min(m, m - target_left)))
        return out

    def select(self, logp, x, masked, step, budget, *, generator=None, **kw):
        H = self.entropy(logp, masked)
        B, L = masked.shape
        out = torch.zeros_like(masked)
        self.last_order = [[] for _ in range(B)]
        self.last_incremental_costs = [[] for _ in range(B)]
        self.last_counts = torch.zeros(B, dtype=torch.long)
        weight = np.ones(L, dtype=np.float64)
        for k, (lo, hi) in enumerate(self.bins):
            weight[lo:min(hi + 1, L)] = math.exp(self.coef[1 + k])
        scale = math.exp(self.coef[0])
        a, b = self.coef[-2:]
        ks = self.counts(masked, step, budget, kw.get("count_span"))
        pred = kw.get("pred")
        defer_rows = None
        if self.rep_defer:
            if pred is None:
                raise ValueError("rep_defer needs the sampler's proposals (pred)")
            xs, ms, ps = x.cpu().numpy(), masked.cpu().numpy(), pred.cpu().numpy()
            defer_rows = [repeat_flags(xs[r], ms[r], ps[r], self.rep_defer, max(0, L - self.span)) for r in range(B)]
        for row in range(B):
            positions = masked[row].nonzero(as_tuple=True)[0]
            n = len(positions)
            if not n:
                continue
            k = min(ks[row], n)
            perm = torch.randperm(n, generator=generator, device="cpu")
            pos = positions.cpu().numpy()[perm.numpy()]
            penalty = np.zeros(n, dtype=np.float64)
            if defer_rows is not None:
                flag = defer_rows[row][pos]
                if flag.any():
                    order = np.argsort(flag, kind="stable")   # deferred positions last, random order kept within groups
                    pos, perm = pos[order], perm[torch.from_numpy(order)]
                    penalty = np.where(flag[order], 1e30, 0.0)
                    self.deferred_total += int(flag.sum())
            h = H[row, positions].cpu().numpy()[perm.numpy()].astype(np.float64)
            u, v = np.power(h + self.h_eps, a), np.power(h + self.h_eps, b)
            incremental = penalty.copy()
            chosen = np.zeros(n, dtype=bool)
            rng = None
            if self.selection == "soft" and k > 1:   # seeded from the run's generator, so runs are reproducible
                rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator)))
            for count in range(k):
                if self.selection == "random" or count == 0:
                    idx = count
                elif self.selection == "greedy":
                    idx = int(np.argmin(np.where(chosen, np.inf, incremental)))
                elif self.selection == "anti":     # the reverse control (advisor, 11-24): the LARGEST incremental cost
                    pool = ~chosen
                    if penalty.any() and (pool & (penalty == 0)).any():
                        pool = pool & (penalty == 0)          # deferred positions still go last
                    idx = int(np.argmax(np.where(pool, incremental - penalty, -np.inf)))
                else:
                    logit = -np.log(incremental + 1e-12) / self.pos_temp
                    logit = np.where(chosen, -np.inf, logit)
                    if penalty.any() and (~chosen & (penalty == 0)).any():
                        logit = np.where(penalty > 0, -np.inf, logit)   # deferred positions strictly last
                    idx = int(np.argmax(logit + rng.gumbel(size=n)))
                cost = float(incremental[idx] - penalty[idx])
                chosen[idx] = True
                out[row, int(pos[idx])] = True
                self.last_order[row].append(int(pos[idx]))
                self.last_incremental_costs[row].append(cost)
                self.last_counts[row] += 1
                if count + 1 < k:
                    dist = np.abs(pos - pos[idx])
                    incremental += scale * weight[dist] * (u[idx] * v + v[idx] * u)
        return out


class PlanPartition(InterferenceBudget):
    """Receding-horizon commit planner (docs/12). At every pass, partition ALL masked positions of a row into R groups,
    R = min(passes left in the budget, masked count), so that the summed predicted within-group interference

        sum over groups g of sum over pairs i < j in g of [D(i -> j) + D(j -> i)]

    is small, D being the fitted pair model (as in InterferenceBudget). Commit ONE group, run the model, and re-plan at
    the next pass with the new state. Every row finishes in exactly the budget, the group sizes follow the state, and
    positions that would be hard to separate later (adjacent, uncertain ones) are spread over different passes from the
    start instead of being left for the last pass. With equal entropies and no re-planning the best partition is a
    strided (dilated) schedule, which is DUS.

    Pair model: log D(i, j) = c0 + w[distance bin] + a log(H_i + eps) + b log(H_j + eps) [+ c log1p(n_between)]. The
    optional last term (order_probe's `distance+entropies+between`, c = -0.61) counts the positions already committed
    strictly between i and j: a written token separates the two sides, the effect behind the treedepth bound of The
    Lattice of Transition Laws (arXiv 2610.11216) and the one-token-per-masked-segment rule of bisection samplers
    (arXiv 2606.22976). It is evaluated on the current state; for pairs beyond the last distance bin it is replaced by a
    mean-field value (the row's committed fraction times that distance) so far pairs stay in per-group sums.

    Partition: greedy, hardest first (descending u + v, with u = (H + eps)^a, v = (H + eps)^b; ties in a random order),
    each position to the group with the least added cost; the first R positions open the R groups. Pairs at least as
    far apart as the last distance bin share one weight, so their part of the cost is kept as per-group sums U_g, V_g
    and only nearer pairs are added one by one. `sweeps` rounds of single-position moves refine the partition.
    `commit` picks the group: 'random' (default: no preference for confident or uncertain positions), 'separator'
    (the group whose members sit closest to the middles of their masked runs, so committing it splits the remaining
    runs best: separators first, as in midpoint / bisection schedules), 'min_cost' (least internal cost per member)
    or 'max_size'."""

    needs_prev = False
    COMMITS = ("random", "separator", "min_cost", "max_size")

    def __init__(self, coef, bins, commit: str = "random", sweeps: int = 0, h_eps: float = 1e-4,
                 temperature: Optional[float] = None, generator: Optional[torch.Generator] = None):
        if commit not in self.COMMITS:
            raise ValueError(f"commit must be one of {self.COMMITS}")
        coef = [float(c) for c in coef]
        nb = len(bins)
        self.c_between = 0.0
        if len(coef) == 1 + nb + 3:                    # distance + entropies + between
            self.c_between, coef = coef[-1], coef[:-1]
        super().__init__(coef, bins, eps=float("inf"), priority="random", k_min=1, k_max=1 << 30, cand=1 << 30,
                         h_eps=h_eps, temperature=temperature)
        self.commit, self.sweeps, self.generator = commit, int(sweeps), generator
        lo_last, hi_last = self.bins[-1]
        if hi_last >= 4096:                      # the last bin is open-ended: everything from its lower edge on is "far"
            self.near, self.far_w = lo_last - 1, math.exp(self.coef[len(self.bins)])
        else:                                    # distances beyond every bin have log weight 0 (as in _bin_weight)
            self.near, self.far_w = hi_last, 1.0
        w = np.full(self.near + 1, self.far_w)
        for k, (lo, hi) in enumerate(self.bins):
            if lo <= self.near:
                w[lo:min(hi, self.near) + 1] = math.exp(self.coef[1 + k])
        self.w_near = w
        self.scale = math.exp(self.coef[0])
        tag = ",between" if self.c_between else ""
        self.name = f"plan_partition(commit={commit},sweeps={self.sweeps}{tag})"
        self.last_order: list[list[int]] = []
        self.last_incremental_costs: list[list[float]] = []
        self.last_plan_cost: list[float] = []
        self.last_groups: list[int] = []

    # ---------------------------------------------------------------------------------------------- pair weights
    def _far_weight(self, pos: np.ndarray, C: Optional[np.ndarray]) -> float:
        """Weight shared by every pair beyond the last distance bin (the between term in mean field)."""
        if C is None or not self.c_between or len(pos) == 0:
            return self.far_w
        span = int(pos[-1]) - int(pos[0]) + 1
        frac = 1.0 - len(pos) / max(span, 1)
        return self.far_w * (1.0 + frac * (self.near + 1)) ** self.c_between

    def _pair_w(self, pa: np.ndarray, pb: np.ndarray, C: Optional[np.ndarray], far: float) -> np.ndarray:
        """Weight of pairs (pa, pb): distance-bin weight times (1 + committed between)^c near, `far` beyond."""
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        d = hi - lo
        near = d <= self.near
        w = np.where(near, self.w_near[np.minimum(d, self.near)], far)
        if C is not None and self.c_between:
            between = C[hi] - C[lo + 1]
            w = np.where(near, w * np.power(1.0 + between, self.c_between), w)
        return w

    # ---------------------------------------------------------------------------------------------- planning
    def _near_pairs(self, pos: np.ndarray):
        """All index pairs (i, j), i < j, with 0 < pos[j] - pos[i] <= near (pos sorted ascending)."""
        n = len(pos)
        hi = np.searchsorted(pos, pos + self.near, side="right")
        cnt = hi - np.arange(n) - 1
        ii = np.repeat(np.arange(n), cnt)
        start = np.repeat(np.cumsum(cnt) - cnt, cnt)
        jj = ii + 1 + (np.arange(cnt.sum()) - start)
        return ii, jj

    def group_costs(self, pos: np.ndarray, u: np.ndarray, v: np.ndarray, assign: np.ndarray, K: int,
                    C: Optional[np.ndarray] = None) -> np.ndarray:
        """[K] predicted internal interference of each group (scaled by exp(c0), comparable with InterferenceBudget).
        `C` is the row's committed-count prefix (C[t] = committed positions in [0, t)) for the between term."""
        far = self._far_weight(pos, C)
        U = np.bincount(assign, weights=u, minlength=K)
        V = np.bincount(assign, weights=v, minlength=K)
        UV = np.bincount(assign, weights=u * v, minlength=K)
        cost = far * (U * V - UV)                             # sum over pairs i < j of (u_i v_j + v_i u_j), far weight
        ii, jj = self._near_pairs(pos)
        same = assign[ii] == assign[jj]
        ii, jj = ii[same], jj[same]
        corr = (self._pair_w(pos[ii], pos[jj], C, far) - far) * (u[ii] * v[jj] + v[ii] * u[jj])
        cost += np.bincount(assign[ii], weights=corr, minlength=K)
        return self.scale * cost

    def plan(self, pos: np.ndarray, u: np.ndarray, v: np.ndarray, R: int, generator=None,
             C: Optional[np.ndarray] = None) -> np.ndarray:
        """Group index in [0, K) for every position (K = min(R, n)); see the class docstring."""
        n = len(pos)
        K = max(1, min(int(R), n))
        if K == 1:
            return np.zeros(n, dtype=np.int64)
        far = self._far_weight(pos, C)
        perm = torch.randperm(n, generator=generator).numpy()
        order = perm[np.argsort(-(u + v)[perm], kind="stable")]
        lo = np.searchsorted(pos, pos - self.near, side="left")
        hi = np.searchsorted(pos, pos + self.near, side="right")
        assign = np.full(n, -1, dtype=np.int64)
        U, V, cnt = np.zeros(K), np.zeros(K), np.zeros(K, dtype=np.int64)

        def cost_to_groups(i: int) -> np.ndarray:
            c = far * (u[i] * V + v[i] * U)
            j = np.arange(lo[i], hi[i])
            j = j[(assign[j] >= 0) & (j != i)]
            if j.size:
                w = self._pair_w(np.full(j.size, pos[i]), pos[j], C, far) - far
                np.add.at(c, assign[j], w * (u[i] * v[j] + v[i] * u[j]))
            return c

        opened = 0
        for i in order:
            if opened < K:                                    # the K hardest positions open the K groups
                g = opened
                opened += 1
            else:
                g = int(np.argmin(cost_to_groups(i)))
            assign[i] = g
            U[g] += u[i]
            V[g] += v[i]
            cnt[g] += 1
        for _ in range(self.sweeps):
            for i in torch.randperm(n, generator=generator).numpy():
                g0 = int(assign[i])
                if cnt[g0] == 1:
                    continue
                U[g0] -= u[i]
                V[g0] -= v[i]
                cnt[g0] -= 1
                assign[i] = -1
                g = int(np.argmin(cost_to_groups(i)))
                assign[i] = g
                U[g] += u[i]
                V[g] += v[i]
                cnt[g] += 1
        return assign

    @staticmethod
    def split_scores(pos: np.ndarray) -> np.ndarray:
        """How close each masked position is to the middle of its run of consecutive masked positions:
        min(p - l, r - p) / (r - l + 1) for the run [l, r] containing p (0 at a run end, about 0.5 at its middle)."""
        n = len(pos)
        if n == 0:
            return np.zeros(0)
        brk = np.flatnonzero(np.diff(pos) > 1)
        starts = np.concatenate(([0], brk + 1))
        ends = np.concatenate((brk, [n - 1]))
        run = np.repeat(np.arange(len(starts)), ends - starts + 1)
        l, r = pos[starts[run]], pos[ends[run]]
        return np.minimum(pos - l, r - pos) / (r - l + 1)

    # ---------------------------------------------------------------------------------------------- decoding
    def select(self, logp, x, masked, step, budget, *, generator=None, **kw):
        g = generator or self.generator
        H = self.entropy(logp, masked)
        B, L = masked.shape
        left = steps_left_of(step, budget)
        a, b = self.coef[-2:]
        out = torch.zeros_like(masked)
        self.last_order = [[] for _ in range(B)]
        self.last_incremental_costs = [[] for _ in range(B)]
        self.last_plan_cost = [0.0] * B
        self.last_groups = [0] * B
        for row in range(B):
            idx = masked[row].nonzero(as_tuple=True)[0]
            n = int(idx.numel())
            if n == 0:
                continue
            R = int(left[row]) if torch.is_tensor(left) else int(left)
            pos = idx.cpu().numpy().astype(np.int64)
            h = H[row, idx].double().cpu().numpy()
            u, v = np.power(h + self.h_eps, a), np.power(h + self.h_eps, b)
            C = None
            if self.c_between:
                comm = (~masked[row]).cpu().numpy().astype(np.int64)
                C = np.concatenate(([0], np.cumsum(comm)))
            K = max(1, min(R, n))
            assign = self.plan(pos, u, v, K, generator=g, C=C)
            costs = self.group_costs(pos, u, v, assign, K, C=C)
            sizes = np.bincount(assign, minlength=K)
            if self.commit == "random":
                grp = int(torch.randint(K, (1,), generator=g))
            elif self.commit == "separator":
                grp = int(np.argmax(np.bincount(assign, weights=self.split_scores(pos), minlength=K)))
            elif self.commit == "min_cost":
                grp = int(np.argmin(costs / np.maximum(sizes, 1)))
            else:
                grp = int(np.argmax(sizes))
            members = np.flatnonzero(assign == grp)
            chosen = pos[members].tolist()
            out[row, chosen] = True
            far = self._far_weight(pos, C)
            inc = [0.0]                                       # marginal costs in position order; they sum to the group cost
            for k in range(1, len(members)):
                mi, mj = members[k], members[:k]
                w = self._pair_w(np.full(k, pos[mi]), pos[mj], C, far)
                inc.append(float(self.scale * (w * (u[mi] * v[mj] + v[mi] * u[mj])).sum()))
            self.last_order[row] = chosen
            self.last_incremental_costs[row] = inc
            self.last_plan_cost[row] = float(costs.sum())
            self.last_groups[row] = K
        return out & masked


class AnchorGrow(Policy):
    """The advisor's order of 2026-11-24: spread K heads out, then let each grow contiguously. The current block (or,
    with block decoding off, the whole generation region [region_start, region_start + region_len)) is cut into K equal
    segments; a pass commits, in every segment that still has masks, its leftmost masked position (direction 'right':
    each head starts at its segment's first position and grows rightward) or its rightmost one ('left'). So the first
    pass of a block places the K heads, every pass commits K positions far apart (one per segment), each next to its
    head's previous token, and a block takes len / K passes. State-only and deterministic."""

    needs_prev = False

    def __init__(self, k: int = 4, direction: str = "right", region_start: int = 0, region_len: int = 0):
        if k < 1:
            raise ValueError("k must be positive")
        if direction not in ("right", "left"):
            raise ValueError("direction must be 'right' or 'left'")
        self.k, self.direction = int(k), direction
        self.region_start, self.region_len = int(region_start), int(region_len)
        self.name = f"anchor_grow(k={self.k},{direction})"

    def select(self, logp, x, masked, step, budget, **kw):
        from mamba2pd.sampler import sampling_config   # lazy: sampler imports this module
        cfg = sampling_config()
        G, o = int(cfg.get("block_len", 0) or 0), int(cfg.get("block_origin", 0) or 0)
        B, L = masked.shape
        out = torch.zeros_like(masked)
        for b in range(B):
            pos = masked[b].nonzero(as_tuple=True)[0]
            if pos.numel() == 0:
                continue
            if G > 0:
                start, length = o + ((int(pos.min()) - o) // G) * G, G
            else:
                start = self.region_start
                length = self.region_len or (L - self.region_start)
            for j in range(self.k):
                lo, hi = start + (j * length) // self.k, start + ((j + 1) * length) // self.k
                seg = pos[(pos >= lo) & (pos < hi)]
                if seg.numel():
                    out[b, seg.min() if self.direction == "right" else seg.max()] = True
        return out & masked


class LowDiscrepancyOrder(Policy):
    """A fixed, state-blind order over the continuation (The Lattice of Transition Laws' "low-discrepancy" rule; on
    MAR image generation it gave the lowest FID): continuation offset k gets the base-2 radical inverse of k (the van
    der Corput sequence), positions are visited in increasing order of that value, and each pass commits the next
    ceil(remaining / passes left) masked positions of the order. Consecutive positions of the order are far apart, so
    a pass spreads over the whole continuation, coarse to fine, like a whole-sequence dilated schedule at any budget.
    `prefix` is the prompt length."""

    name = "lowdisc"
    needs_prev = False

    def __init__(self, prefix: int = 0):
        self.prefix = int(prefix)
        self._rank: dict[int, np.ndarray] = {}

    @staticmethod
    def radical_inverse(k: np.ndarray) -> np.ndarray:
        k = np.asarray(k, dtype=np.int64).copy()
        out, f = np.zeros(len(k)), 0.5
        while k.any():
            out += f * (k & 1)
            k >>= 1
            f /= 2
        return out

    def rank_for(self, L: int) -> np.ndarray:
        if L not in self._rank:
            n = L - self.prefix
            rank = np.full(L, np.inf)
            rank[self.prefix:] = self.radical_inverse(np.arange(n))
            self._rank[L] = rank
        return self._rank[L]

    def select(self, logp, x, masked, step, budget, **kw):
        B, L = masked.shape
        rank = torch.as_tensor(self.rank_for(L), dtype=torch.float32, device=masked.device)
        score = (-rank).expand(B, L).masked_fill(~masked, float("-inf"))
        return _top_k_per_row(score, floor_count(masked, step, budget)) & masked


class SegmentSplit(Policy):
    """Bisection-style schedule at a fixed budget (after the separator idea of "Walk fast but be careful", arXiv
    2606.22976, and the midpoint rule of The Lattice of Transition Laws): each pass commits n = ceil(remaining /
    passes left) positions, shared over the runs of consecutive masked positions in proportion to their lengths
    (largest remainder), and inside a run of length l with c picks at its c equal-division points. While a pass has
    fewer picks than runs, every run gets at most one token, which is the one-token-per-masked-segment condition under
    which a Markov chain's parallel error is zero. It reads only which positions are written, not the model."""

    name = "split"
    needs_prev = False

    def select(self, logp, x, masked, step, budget, **kw):
        out = torch.zeros_like(masked)
        B, L = masked.shape
        need = floor_count(masked, step, budget)
        for row in range(B):
            pos = masked[row].nonzero(as_tuple=True)[0].cpu().numpy()
            n = len(pos)
            k = min(int(need[row]), n)
            if k <= 0:
                continue
            brk = np.flatnonzero(np.diff(pos) > 1)
            starts = np.concatenate(([0], brk + 1))
            ends = np.concatenate((brk, [n - 1]))
            lens = ends - starts + 1
            share = lens * k / n
            picks = np.floor(share).astype(np.int64)
            rest = k - int(picks.sum())
            if rest > 0:
                order = np.lexsort((-lens, -(share - picks)))  # largest remainder, longer runs first on ties
                picks[order[:rest]] += 1
            chosen = []
            for s0, ln, c in zip(starts, lens, picks):
                if c <= 0:
                    continue
                offs = np.unique(np.minimum(((np.arange(1, c + 1) * ln) // (c + 1)), ln - 1))
                chosen.extend(pos[s0 + offs].tolist())
            out[row, chosen] = True
        return out & masked


class KLASS(Policy):
    """KLASS-style rule: commit when the top-1 probability exceeds tau_conf AND the KL between this
    step's and the previous step's distribution at the position is below tau_kl. Needs `prev` (the
    previous StepView, which holds the previous logp); at the first step it reduces to the threshold."""

    name = "klass"
    needs_prev = True      # the only shipped rule that reads prev.logp

    def __init__(self, tau_conf: float = 0.9, tau_kl: float = 0.05):
        self.tau_conf, self.tau_kl = tau_conf, tau_kl

    def select(self, logp, x, masked, step, budget, *, prev=None, **kw):
        conf = _confidence(logp, masked, kw.get("conf"))
        ok = conf > math.log(self.tau_conf)
        if prev is not None and prev.logp.shape == logp.shape:
            kl = kl_to_previous(logp, prev.logp)
            ok = ok & (kl < self.tau_kl)
        return ok & masked


def kl_to_previous(logp: torch.Tensor, prev_logp: torch.Tensor) -> torch.Tensor:
    """KL(p_t || p_{t-1}) per position, computed in float32 with the -inf entries handled."""
    p = logp.float().exp()
    diff = (logp.float() - prev_logp.float()).clamp(min=-1e4, max=1e4)
    return (p * diff).sum(dim=-1)


class RandomRate(Policy):
    """Per row and per step draw k ~ LogUniform[k_min, k_max] and commit the k most confident masked
    positions. Covers the commits-per-step axis of the deployment regime with one trajectory family."""

    name = "random_rate"
    needs_prev = False

    def __init__(self, k_min: int = 1, k_max: int = 128, generator: Optional[torch.Generator] = None):
        self.k_min, self.k_max, self.generator = int(k_min), int(k_max), generator

    def select(self, logp, x, masked, step, budget, *, generator=None, **kw):
        g = generator or self.generator
        B = masked.shape[0]
        u = torch.rand(B, generator=g, device="cpu")
        lo, hi = math.log(self.k_min), math.log(self.k_max)
        k = torch.exp(lo + u * (hi - lo)).round().long().clamp(min=self.k_min, max=self.k_max).to(masked.device)
        conf = _confidence(logp, masked, kw.get("conf"))
        return _top_k_per_row(conf, torch.minimum(k, masked.sum(dim=1))) & masked


class RandomOrder(Policy):
    """MDLM-style reference: commit min(p, |M|) masked positions chosen uniformly at random each step
    (no confidence ordering at all), the token being the sampler's proposal. With p = 1 and sampled
    tokens this is ancestral masked-diffusion sampling one position at a time, the slow quality
    reference; with p = 8 it is the paper's rate without its confidence ordering."""

    name = "random_order"
    needs_prev = False

    def __init__(self, p: int = 8, generator: Optional[torch.Generator] = None):
        self.p, self.generator = int(p), generator
        self.name = f"random_order(p={self.p})"

    def select(self, logp, x, masked, step, budget, *, generator=None, **kw):
        g = generator or self.generator
        B, L = masked.shape
        score = torch.rand(B, L, generator=g, device="cpu").to(masked.device).masked_fill(~masked, -1.0)
        k = torch.minimum(torch.full((B,), self.p, dtype=torch.long, device=masked.device), masked.sum(dim=1))
        return _top_k_per_row(score, k) & masked


def dus_groups(block: int, base: int = 2) -> list[list[int]]:
    """The dilated groups of DUS (Luxembourg et al., arXiv 2506.19037 v5, Sec. 3.5, Eqs. 8-9) for one block, as
    0-based offsets, coarse to fine: R = ceil(log_a B), s_t = floor(B / a^t), and I_t = {k not in an earlier group :
    k mod s_t = 0}; the last group is merged into the one before it when smaller. The paper defines the schedule for
    B a power of a (its example B = 8, a = 2 gives {0, 4}, {2, 6}, {1, 3, 5, 7}); other sizes make s_R = 0 and are
    rejected here rather than patched."""
    block, base = int(block), int(base)
    if block < 2 or base < 2:
        raise ValueError("DUS needs block >= 2 and base >= 2")
    R, x = 0, 1
    while x < block:
        x *= base
        R += 1
    if x != block:
        raise ValueError(f"DUS is defined for a block size that is a power of the base; got B={block}, a={base}")
    used: set[int] = set()
    groups: list[list[int]] = []
    for t in range(1, R + 1):
        s = block // base ** t
        g = [k for k in range(block) if k % s == 0 and k not in used]
        used.update(g)
        groups.append(g)
    if len(groups) >= 2 and len(groups[-1]) < len(groups[-2]):
        groups[-2] = sorted(groups[-2] + groups[-1])
        groups.pop()
    return groups


class DUSBlocks(Policy):
    """DUS as published (arXiv 2506.19037 v5, Secs. 3.5 and 3.7): the continuation is decoded in semi-autoregressive
    blocks of `block` positions, left to right, and inside the current block each step commits the next dilated group
    of `dus_groups` (coarse to fine), fixed in advance and independent of the model's outputs. The whole group is
    committed at once, so the current group is the first one with a masked position; the policy needs no state.
    NFE = (continuation / B) * log_a B: 120 for 768 tokens at B = 32 and 72 at B = 64 (no integer B gives 96).
    `prefix` is the prompt length: blocks start at position `prefix` of each row."""

    name = "dus_blocks"
    needs_prev = False

    def __init__(self, block: int = 32, base: int = 2, prefix: int = 0):
        self.block, self.base, self.prefix = int(block), int(base), int(prefix)
        self.groups = dus_groups(self.block, self.base)
        self.name = f"dus_blocks(B={self.block},a={self.base})"

    def select(self, logp, x, masked, step, budget, **kw):
        out = torch.zeros_like(masked)
        B, L = masked.shape
        for row in range(B):
            idx = masked[row].nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            first = int(idx.min())
            start = self.prefix + ((first - self.prefix) // self.block) * self.block if first >= self.prefix else first
            for g in self.groups:
                pos = [start + k for k in g if start + k < L and bool(masked[row, start + k])]
                if pos:
                    out[row, pos] = True
                    break
        return out & masked


class DUSPostFilter(Policy):
    """Random order with DUS's post-filter (arXiv 2506.19037 v5, Sec. 4.4, Eq. 13 and Algorithm 1), held at exactly p
    commits per pass so its pass count matches the fixed-rate arms. Candidates come in a fresh random order; one is
    accepted when its distance to every candidate already accepted this pass is at least gap = max(1, floor(M_rem *
    g0 / B)), with M_rem the row's masked count and B the continuation length (the paper's block, here the whole
    continuation). DUS leaves rejected candidates masked and so may add passes; to keep the pass count fixed this
    version instead lowers the gap one step at a time and rescans the rejected candidates until p are accepted
    (`last_relaxed` counts the rows that needed it). g0 defaults to B / p, the largest spacing p positions can have."""

    name = "dus_filter"
    needs_prev = False

    def __init__(self, p: int = 8, block: int = 768, g0: Optional[int] = None, generator: Optional[torch.Generator] = None):
        self.p, self.block = int(p), int(block)
        self.g0 = int(g0) if g0 else max(1, self.block // self.p)
        self.generator = generator
        self.name = f"dus_filter(p={self.p},g0={self.g0},B={self.block})"
        self.last_relaxed = 0

    def gap(self, n_masked: int) -> int:
        return max(1, (int(n_masked) * self.g0) // self.block)

    def select(self, logp, x, masked, step, budget, *, generator=None, **kw):
        g = generator or self.generator
        out = torch.zeros_like(masked)
        B, L = masked.shape
        self.last_relaxed = 0
        for row in range(B):
            idx = masked[row].nonzero(as_tuple=True)[0].cpu()
            n = int(idx.numel())
            if n == 0:
                continue
            k = min(self.p, n)
            cand = idx[torch.randperm(n, generator=g)].numpy()
            gap = self.gap(n)
            chosen: list[int] = []
            taken = np.zeros(n, dtype=bool)
            relaxed = False
            while len(chosen) < k:
                for ci in range(n):
                    if taken[ci]:
                        continue
                    pos = int(cand[ci])
                    if all(abs(pos - c) >= gap for c in chosen):
                        chosen.append(pos)
                        taken[ci] = True
                        if len(chosen) == k:
                            break
                if len(chosen) < k:
                    gap -= 1
                    relaxed = True
            self.last_relaxed += int(relaxed)
            out[row, chosen] = True
        return out & masked


class Noisy(Policy):
    """DART-style noise injection around a base policy: with probability eps per row and step, add
    k_extra masked positions drawn uniformly from the bottom `pool_frac` of the confidence ranking
    (forced low-confidence commits, i.e. simulated false locks); with probability withhold per row,
    remove the base policy's single most confident commit (an easy token left masked late).
    States produced this way must be relabelled with the expert, never with their own final output."""

    name = "noisy"

    def __init__(self, base: Policy, eps: float = 0.1, k_extra: int = 2, pool_frac: float = 0.5,
                 withhold: float = 0.1, generator: Optional[torch.Generator] = None):
        self.base, self.eps, self.k_extra, self.pool_frac, self.withhold = base, eps, int(k_extra), pool_frac, withhold
        self.generator = generator
        self.name = f"noisy({base.name})"

    @property
    def needs_prev(self) -> bool:
        return bool(getattr(self.base, "needs_prev", True))

    def select(self, logp, x, masked, step, budget, *, aux=None, prev=None, generator=None, **kw):
        g = generator or self.generator
        commit = self.base.select(logp, x, masked, step, budget, aux=aux, prev=prev, generator=g, **kw) & masked
        B, L = masked.shape
        conf = _confidence(logp, masked, kw.get("conf"))
        u = torch.rand(B, 2, generator=g, device="cpu")
        add_rows = (u[:, 0] < self.eps).to(masked.device)
        drop_rows = (u[:, 1] < self.withhold).to(masked.device)
        if bool(add_rows.any()):
            # bottom pool_frac of the masked positions by confidence, per row
            n_masked = masked.sum(dim=1)
            pool_k = (n_masked.float() * self.pool_frac).ceil().long().clamp(min=1)
            worst_first = (-conf).masked_fill(~masked, float("-inf"))
            pool = _top_k_per_row(worst_first, pool_k) & masked
            noise = torch.rand(B, L, generator=g, device="cpu").to(masked.device).masked_fill(~pool, -1.0)
            extra = _top_k_per_row(noise, torch.minimum(pool_k, torch.full_like(pool_k, self.k_extra))) & pool
            commit = commit | (extra & add_rows.unsqueeze(1))
        if bool(drop_rows.any()):
            best = _top_k_per_row(conf.masked_fill(~commit, float("-inf")), torch.ones(B, dtype=torch.long, device=masked.device)) & commit
            commit = commit & ~(best & drop_rows.unsqueeze(1))
        return commit


class OraclePolicy(Policy):
    """Diagnostic: commit the masked positions whose argmax equals a fixed target sequence x_star
    (up to `cap` extras above the uniform floor, which is filled by confidence). Executes Learn2PD's
    EGP hindsight oracle as a policy (docs/01 §3.5 D3)."""

    name = "oracle"
    needs_prev = False

    def __init__(self, x_star: torch.Tensor, cap: Optional[int] = None, floor: bool = True):
        self.x_star, self.cap, self.floor = x_star, cap, floor

    def select(self, logp, x, masked, step, budget, **kw):
        pred = kw.get("pred")
        if pred is None:
            pred = logp.argmax(dim=-1)
        agree = (pred == self.x_star.to(pred.device)) & masked
        if not self.floor:
            return agree
        conf = _confidence(logp, masked, kw.get("conf"))
        k = floor_count(masked, step, budget)
        # floor: agreeing positions first (ranked by confidence), then the rest by confidence.
        # Offset the LOSERS, never the winners: `conf + agree * 1e6` puts every agreeing position at
        # magnitude 1e6, where the float32 spacing is 0.0625, so all the confident ones (log p > -0.06
        # on the real model) collapse to one value and the stable sort falls back to position order --
        # the oracle would fill its floor left to right instead of most-confident-first. Subtracting
        # from the disagreeing ones keeps every confidence exact (-inf - 1e6 stays -inf).
        ranked = torch.where(agree, conf, conf - 1e6)
        floor_mask = _top_k_per_row(ranked, k) & masked
        if self.cap is None:
            return floor_mask | agree
        extra_score = conf.masked_fill(~(agree & ~floor_mask), float("-inf"))
        extras = _top_k_per_row(extra_score, torch.full((masked.shape[0],), self.cap, dtype=torch.long, device=masked.device)) & agree & ~floor_mask
        return floor_mask | extras


class ControllerPolicy(Policy):
    """The learned lock controller. `controller` maps features to per-position decision logits
    (s_i - tau, see mamba2pd.controller); `feature_fn(logp, x, masked, step, budget, aux, prev)` builds
    the feature tensor. Locks every masked position with sigmoid(decision) > lock_p. Exposes the
    decision probabilities as `scores` so FloorPlusExtras can rank the schedule floor by them."""

    name = "controller"

    def __init__(self, controller, feature_fn, lock_p: float = 0.95):
        self.controller, self.feature_fn, self.lock_p = controller, feature_fn, lock_p
        self.last_probs: Optional[torch.Tensor] = None
        self._cache: Optional[tuple] = None   # (logp, masked, aux, prev, step, budget, probs) of one step
        self._feats: Optional[tuple] = None   # (weakref logp, weakref masked, step, budget, feats)

    @property
    def needs_prev(self) -> bool:
        """The controller needs `prev` only when its feature spec has the cross-step group; the closure
        `features.make_feature_fn` builds says so, and an unknown feature_fn is assumed to need it."""
        return bool(getattr(self.feature_fn, "needs_prev", True))

    def take_feats(self, logp, masked, step: int, budget: int):
        """The feature tensor [B, L, D] this policy built for exactly this step, or None.

        `trace.TraceRecorder` would otherwise rebuild it from scratch -- a second `logp[rows]` copy and
        a second full feature build per kept step, which on the real model is another [B, L, V] float32
        tensor and the three vocabulary-sized temporaries of `features._local_stats`. The step is
        identified by the identity of the very tensors the features were built from, held through
        weakrefs so the previous step's [B, L, V] logits are never pinned by this cache (`feats` itself
        is [B, L, D], 42 MB at B=16, L=1024, D=651). A miss simply means the recorder builds them."""
        c = self._feats
        if c is None:
            return None
        lp_ref, mk_ref, st, bg, feats = c
        if not (same_step(st, step) and same_step(bg, budget)):
            return None
        if lp_ref() is not logp or mk_ref() is not masked:
            return None
        return feats

    @torch.no_grad()
    def probs(self, logp, x, masked, step, budget, *, aux=None, prev=None, full_masked=None) -> torch.Tensor:
        """Lock probabilities for this step, memoised across the `scores` / `select` pair.

        FloorPlusExtras ranks the schedule floor by `scores` and then asks `select` which positions the
        controller wants: without the memo that is two feature builds and two controller forwards for one
        denoising step, and on the real model a feature build materialises exp(logp) over [B, L, 50257]
        and five d_model -> proj_dim projections. The controller is frozen and in eval mode under no_grad,
        so the second call is exactly the first. The memo holds the very objects it was built from and
        compares them with `is` (never `id()`, whose values are recycled once a tensor is freed), and it is
        dropped as soon as `select` has read it, so no [B, L, V] logp stays pinned between steps or between
        batches. A caller that passes anything else misses the memo and recomputes, so the result never
        differs from computing it every time.

        Under block-wise decoding (sampler.block_window) `masked` is the current block and `full_masked` the true
        masked set: the features (and so the controller's view of the state) are built from the full state, and the
        probabilities are zero outside the block."""
        c = self._cache
        if c is not None and c[0] is logp and c[1] is masked and c[2] is aux and c[3] is prev \
                and same_step(c[4], step) and same_step(c[5], budget):
            p = c[6]
        else:
            fm = masked if full_masked is None else full_masked
            feats = self.feature_fn(logp, x, fm, step, budget, aux, prev)
            p = self.controller.lock_prob(feats, fm)
            if full_masked is not None:
                p = p.masked_fill(~masked, 0.0)
            self._cache = (logp, masked, aux, prev, step, budget, p)
            self._feats = (weakref.ref(logp), weakref.ref(fm), step, budget, feats)
        self.last_probs = p
        return p

    def scores(self, logp, x, masked, step, budget, *, aux=None, prev=None, **kw):
        p = self.probs(logp, x, masked, step, budget, aux=aux, prev=prev, full_masked=kw.get("full_masked"))
        return p.masked_fill(~masked, float("-inf"))

    def select(self, logp, x, masked, step, budget, *, aux=None, prev=None, generator=None, **kw):
        p = self.probs(logp, x, masked, step, budget, aux=aux, prev=prev, full_masked=kw.get("full_masked"))
        self._cache = None
        return (p > self.lock_p) & masked


class FloorPlusExtras(Policy):
    """Deployment rule (docs/01 §3.5 level 0 (iii); the released TraceLock's own semantics): commit the
    uniform schedule's floor k_t = ceil(|M| / steps_left) positions ranked by the extra policy's scores,
    plus at most `cap` further positions that the extra policy wants to lock (ranked by its scores).
    cap = 0 is the reference schedule re-ranked by the controller; cap = None is uncapped.
    `lock_dropout` drops each extra lock independently with that probability (roll-in exploration)."""

    name = "floor_plus"

    def __init__(self, extra: Policy, cap: Optional[int] = 32, lock_dropout: float = 0.0,
                 generator: Optional[torch.Generator] = None, floor: bool = True, floor_by: Optional[str] = None):
        self.extra, self.cap, self.lock_dropout, self.generator, self.floor = extra, cap, lock_dropout, generator, floor
        self.floor_by = floor_by          # None = sampler.sampling_config()["floor_by"] ("extra" | "rank") at call time
        self.floor_mode, self.floor_rate = None, None   # None = sampler.sampling_config()["floor_mode" / "floor_rate"]
        self.name = f"floor_plus({extra.name},cap={cap})"
        self.last_extras: Optional[torch.Tensor] = None

    def _floor_by(self) -> str:
        if self.floor_by is not None:
            return self.floor_by
        from mamba2pd.sampler import sampling_config   # lazy: sampler imports this module
        return sampling_config().get("floor_by", "extra")

    def _floor_count(self, masked, step, budget):
        """spread: ceil(remaining / steps_left) (UniformSchedule); rate: min(floor_rate, remaining) (FixedRate).
        The mode comes from the global sampling config (configure_sampling floor_mode / floor_rate)."""
        from mamba2pd.sampler import sampling_config   # lazy: sampler imports this module
        cfg = sampling_config()
        if self.floor_mode is not None:
            mode, rate = self.floor_mode, self.floor_rate
        else:
            mode, rate = cfg.get("floor_mode", "spread"), cfg.get("floor_rate", 8)
        if mode == "rate":
            return torch.minimum(masked.sum(dim=1), torch.full((masked.shape[0],), int(rate), dtype=torch.long, device=masked.device))
        _no_spread_under_blocks("the spread floor (--floor-mode spread)")
        return floor_count(masked, step, budget)

    @property
    def needs_prev(self) -> bool:
        return bool(getattr(self.extra, "needs_prev", True))

    def scores(self, logp, x, masked, step, budget, *, aux=None, prev=None, **kw):
        return self.extra.scores(logp, x, masked, step, budget, aux=aux, prev=prev, conf=kw.get("conf"), rank=kw.get("rank"),
                                 full_masked=kw.get("full_masked"))

    def select(self, logp, x, masked, step, budget, *, aux=None, prev=None, generator=None, **kw):
        g = generator or self.generator
        fm = kw.get("full_masked")
        score = self.extra.scores(logp, x, masked, step, budget, aux=aux, prev=prev, conf=kw.get("conf"), rank=kw.get("rank"),
                                  full_masked=fm)
        want = self.extra.select(logp, x, masked, step, budget, aux=aux, prev=prev, generator=g,
                                 conf=kw.get("conf"), pred=kw.get("pred"), rank=kw.get("rank"), full_masked=fm) & masked
        if self.floor:
            k = self._floor_count(masked, step, budget)
            # "rank": the floor keeps the sampler's order (random under a large rank noise) and the controller
            # only adds extras; "extra": the floor is re-ranked by the controller (TraceLock's semantics)
            floor_score = _confidence(logp, masked, _rank_of(kw)) if self._floor_by() == "rank" else score
            floor_mask = _top_k_per_row(floor_score, k) & masked
        else:
            floor_mask = torch.zeros_like(masked)
        extras = want & ~floor_mask
        if self.cap is not None:
            capk = torch.full((masked.shape[0],), int(self.cap), dtype=torch.long, device=masked.device)
            extras = _top_k_per_row(score.masked_fill(~extras, float("-inf")), capk) & extras
        if self.lock_dropout > 0 and bool(extras.any()):
            keep = torch.rand(extras.shape, generator=g, device="cpu").to(extras.device) >= self.lock_dropout
            extras = extras & keep
        self.last_extras = extras
        return floor_mask | extras


class DependencyGate(Policy):
    """H5 (docs/01 §3.4b): before committing the positions an inner policy chose, defer to the next step any candidate
    whose dependency with an already kept, higher-scored candidate exceeds `delta` -- two positions that read each other
    should not be filled in the same parallel step. kind='ssd': the dependency is the SSD dual form of the last Mamba
    block (mamba2pd.ssd; needs aux['ssd_in_fwd'/'ssd_in_rev'] from hooks.AuxCapture(capture_ssd=True)). kind='distance':
    the pair conflicts when |i - j| < delta (delta is then a minimum distance in positions). With `refill`, every deferred
    candidate of the inner policy's floor is replaced by the next masked position in the sampler's order (`rank`; the
    inner's score when there is none) that does not conflict with the kept set, so the floor's commit count (and the
    step count) is unchanged and only the placement of the parallel commits changes; deferred extras (an inner
    FloorPlusExtras' `last_extras`) are not refilled, they were optional. `keep_min` candidates always pass (progress)."""

    name = "depgate"

    def __init__(self, inner: Policy, delta: float, keep_min: int = 1, kind: str = "ssd", refill: bool = False,
                 ssd_modules=None, eos_id: Optional[int] = 50256):
        if kind not in ("ssd", "distance"):
            raise ValueError(f"unknown gate kind {kind!r}")
        self.inner, self.delta, self.keep_min, self.kind, self.refill = inner, float(delta), int(keep_min), kind, bool(refill)
        self.ssd_modules = ssd_modules          # (forward Mamba2, reverse Mamba2) of the hooked block, hooks.AuxCapture.ssd_modules
        self.eos_id = eos_id                    # two adjacent EOS proposals do not conflict (EOS padding of SFT models)
        self.name = f"depgate({inner.name},{kind}={self.delta:g}{',refill' if refill else ''})"
        self.last_extras: Optional[torch.Tensor] = None
        self.deferred_total = 0
        self.refilled_total = 0
        self.candidates_total = 0

    @property
    def needs_prev(self) -> bool:
        return bool(getattr(self.inner, "needs_prev", True))

    @property
    def needs_ssd(self) -> bool:
        return self.kind == "ssd"

    @property
    def last_choice(self):
        return getattr(self.inner, "last_choice", None)

    def scores(self, logp, x, masked, step, budget, *, aux=None, prev=None, **kw):
        return self.inner.scores(logp, x, masked, step, budget, aux=aux, prev=prev, **kw)

    def select(self, logp, x, masked, step, budget, *, aux=None, prev=None, generator=None, **kw):
        from mamba2pd.ssd import distance_conflict, gate_candidates, scan_tensors, ssd_dependency   # lazy: torch-heavy
        if self.kind == "ssd":
            from mamba2pd.sampler import sampling_config
            if sampling_config().get("block_mode") == "blockar":
                raise ValueError("the SSD gate reads one reverse in_proj call; Block-AR runs the reverse scan per segment")
        if self.kind == "ssd" and (aux is None or "ssd_in_fwd" not in aux or self.ssd_modules is None):
            raise RuntimeError("DependencyGate(kind='ssd') needs aux['ssd_in_fwd'] / ['ssd_in_rev'] and the hooked Mamba2 modules "
                               "(build the model with want_ssd=True and pass hooks.AuxCapture.ssd_modules)")
        # scores first: a controller caches its lock probabilities for the select that follows (select clears the cache)
        score = self.inner.scores(logp, x, masked, step, budget, aux=aux, prev=prev, **kw)
        commit = self.inner.select(logp, x, masked, step, budget, aux=aux, prev=prev, generator=generator, **kw) & masked
        L = masked.shape[1]
        if self.kind == "ssd":
            m_fwd, m_rev = self.ssd_modules
            fwd = scan_tensors(m_fwd, aux["ssd_in_fwd"])
            rev = scan_tensors(m_rev, aux["ssd_in_rev"])
            thr = self.delta
        else:
            thr = 0.5                                       # distance_conflict is 0 / 1
        out = torch.zeros_like(commit)
        extras_mask = getattr(self.inner, "last_extras", None) if self.refill else None
        order = kw.get("rank")
        order = score if order is None else order
        for b in range(masked.shape[0]):
            cand = commit[b].nonzero(as_tuple=True)[0]
            if cand.numel() <= 1:
                out[b] = commit[b]
                continue
            dep = ssd_dependency(fwd, rev, b, L) if self.kind == "ssd" else distance_conflict(int(round(self.delta)))
            pred = kw.get("pred")
            if self.kind == "distance" and self.eos_id is not None and pred is not None:
                eos_b = pred[b] == self.eos_id
                base_dep = dep

                def dep(a_, c_, _base=base_dep, _eos=eos_b):
                    return _base(a_, c_) * (~(_eos[a_] & _eos[c_])).float()
            pool = pool_score = None
            refill_n = None
            if self.refill:
                pool = (masked[b] & ~commit[b]).nonzero(as_tuple=True)[0]
                pool_score = order[b, pool].float()
            keep, extra = gate_candidates(dep, cand, score[b, cand].float(), thr, keep_min=self.keep_min)
            if self.refill and pool is not None and pool.numel() and not bool(keep.all()):
                deferred = cand[~keep]
                refill_n = int(deferred.numel()) if extras_mask is None else int((~extras_mask[b, deferred]).sum())
                _, extra = gate_candidates(dep, cand[keep], score[b, cand[keep]].float(), thr, keep_min=int(keep.sum()),
                                           pool=pool, pool_score=pool_score, refill_n=refill_n)
            out[b, cand[keep]] = True
            if extra.numel():
                out[b, extra] = True
            self.deferred_total += int((~keep).sum())
            self.refilled_total += int(extra.numel())
        self.candidates_total += int(commit.sum())
        le = getattr(self.inner, "last_extras", None)
        self.last_extras = None if le is None else (le & out)
        return out


class Mixture(Policy):
    """DAgger roll-in: at every step, each row follows the expert's commit set with probability beta and
    the learner's otherwise (per-row, per-step mixing, so 'deviate then recover' states are visited).
    The last draw is exposed as `last_choice` [B] (0 = expert, 1 = learner) for the recorder."""

    name = "mixture"

    def __init__(self, expert: Policy, learner: Policy, beta: float, generator: Optional[torch.Generator] = None):
        self.expert, self.learner, self.beta, self.generator = expert, learner, beta, generator
        self.name = f"mixture({expert.name},{learner.name},beta={beta})"
        self.last_choice: Optional[torch.Tensor] = None
        self.last_extras: Optional[torch.Tensor] = None

    @property
    def needs_prev(self) -> bool:
        return bool(getattr(self.expert, "needs_prev", True)) or bool(getattr(self.learner, "needs_prev", True))

    def select(self, logp, x, masked, step, budget, *, aux=None, prev=None, generator=None, **kw):
        g = generator or self.generator
        B = masked.shape[0]
        use_expert = (torch.rand(B, generator=g, device="cpu") < self.beta).to(masked.device)
        e = self.expert.select(logp, x, masked, step, budget, aux=aux, prev=prev, generator=g, conf=kw.get("conf"), pred=kw.get("pred"),
                               rank=kw.get("rank"), full_masked=kw.get("full_masked")) & masked
        l = self.learner.select(logp, x, masked, step, budget, aux=aux, prev=prev, generator=g, conf=kw.get("conf"), pred=kw.get("pred"),
                                rank=kw.get("rank"), full_masked=kw.get("full_masked")) & masked
        self.last_choice = (~use_expert).long()
        le = getattr(self.learner, "last_extras", None)
        self.last_extras = None if le is None else (le & ~use_expert.unsqueeze(1))
        return torch.where(use_expert.unsqueeze(1), e, l)

    def scores(self, logp, x, masked, step, budget, *, aux=None, prev=None, **kw):
        return self.learner.scores(logp, x, masked, step, budget, aux=aux, prev=prev, **kw)


def get_policy(name: str, **kwargs) -> Policy:
    """Factory for the controller-free policies (the learned ones need a checkpoint; see eval.py)."""
    name = name.lower()
    if name == "uniform":
        return UniformSchedule()
    if name == "threshold":
        return ConfidenceThreshold(**kwargs)
    if name in ("fixed", "fixed_rate", "expert"):
        return FixedRate(**kwargs)
    if name == "klass":
        return KLASS(**kwargs)
    if name == "random_rate":
        return RandomRate(**kwargs)
    if name == "random_order":
        return RandomOrder(**kwargs)
    if name in ("entropy_bounded", "eb"):
        return EntropyBounded(**kwargs)
    if name == "noisy":
        base = kwargs.pop("base", None) or FixedRate(8)
        if isinstance(base, str):
            base = get_policy(base)
        return Noisy(base, **kwargs)
    raise ValueError(f"unknown policy {name!r} (uniform, threshold, fixed, klass, random_rate, random_order, noisy)")
