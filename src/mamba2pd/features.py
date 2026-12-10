"""Controller input features (docs/01 Phase 2 feature table, as amended by §3.5).

All features are functions of the *current* pre-commit state (Markov) except the optional cross-step
group, which is policy-dependent (its scale grows with the number of tokens committed at the previous
step) and is therefore normalised by that count and kept as an ablation group.

Layout of one position's feature vector, in this order (see `FeatureSpec.names()`):
- hidden (5 * proj_dim): projections of the last three block outputs h(N-2), h(N-1), h(N) and of the
  two deltas h(N-1)-h(N-2), h(N)-h(N-1)  [needs aux['h'] of shape [B, L, 3, d]]
- local (3): top-1 log-prob, top-1 minus top-2 log-prob margin, entropy of p_{t,i}
- global (6): committed fraction, steps-left fraction, required rate |M| / (L * steps_left),
  log1p(|C_{t-1}|) / log1p(L), mean and min top-1 log-prob over the masked positions of the row
- mamba (2): log(||h_fwd|| / ||h_bwd||) and cos(h_fwd, h_bwd) at the last block  [needs aux['h_fwd'], aux['h_bwd']]
- cross_step (3, ablation): KL(p_t || p_{t-1}) and the relative forward/backward state deltas, each
  divided by max(1, |C_{t-1}|)  [needs prev]
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FeatureSpec:
    proj_dim: int = 128
    hidden: bool = True
    local: bool = True
    glob: bool = True
    mamba: bool = True
    cross_step: bool = False

    def dim(self) -> int:
        return len(self.names())

    def names(self) -> list[str]:
        n: list[str] = []
        if self.hidden and self.proj_dim > 0:
            for g in ("h2", "h1", "h0", "d1", "d0"):
                n += [f"{g}_{i}" for i in range(self.proj_dim)]
        if self.local:
            n += ["top1_logp", "margin", "entropy"]
        if self.glob:
            n += ["committed_frac", "steps_left_frac", "required_rate", "prev_commit_log", "row_mean_conf", "row_min_conf"]
        if self.mamba:
            n += ["log_norm_ratio_fwd_bwd", "cos_fwd_bwd"]
        if self.cross_step:
            n += ["kl_prev", "delta_fwd_rel", "delta_bwd_rel"]
        return n

    def to_dict(self) -> dict:
        return dict(proj_dim=self.proj_dim, hidden=self.hidden, local=self.local, glob=self.glob,
                    mamba=self.mamba, cross_step=self.cross_step)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpec":
        return cls(**{k: d[k] for k in ("proj_dim", "hidden", "local", "glob", "mamba", "cross_step") if k in d})

    @classmethod
    def confidence_only(cls) -> "FeatureSpec":
        return cls(proj_dim=0, hidden=False, local=True, glob=True, mamba=False, cross_step=False)


class Projection(nn.Module):
    """Fixed linear map d_model -> k for the hidden-state groups. Fit once by PCA on a sample of
    last-block outputs (`fit`), then frozen and saved with the controller; a random orthogonal map is
    the fallback when no sample is available (`random_init`). Applied to the three block outputs and
    to the two deltas alike (the deltas live in the same space)."""

    def __init__(self, d_model: int, k: int):
        super().__init__()
        self.d_model, self.k = int(d_model), int(k)
        self.register_buffer("weight", torch.zeros(self.d_model, self.k))
        self.register_buffer("mean", torch.zeros(self.d_model))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, h: torch.Tensor) -> "Projection":
        """h: [N, d_model] sample of hidden states (N >> k)."""
        h = h.float().reshape(-1, self.d_model)
        self.mean.copy_(h.mean(dim=0))
        q = min(self.k, h.shape[0] - 1, self.d_model)
        _, _, v = torch.pca_lowrank(h - self.mean, q=q, center=False)
        w = torch.zeros(self.d_model, self.k, device=h.device)
        w[:, :q] = v[:, :q]
        self.weight.copy_(w)
        self.fitted.fill_(True)
        return self

    @torch.no_grad()
    def random_init(self, seed: int = 0) -> "Projection":
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(self.d_model, self.k, generator=g)
        q, _ = torch.linalg.qr(a)
        self.weight.copy_(q[:, : self.k])
        self.mean.zero_()
        self.fitted.fill_(True)
        return self

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return (h.float() - self.mean) @ self.weight

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        """Project a difference of hidden states (no mean subtraction)."""
        return h.float() @ self.weight


CHUNK_ELEMS = 1 << 24
"""Vocabulary elements per temporary in `_local_stats` (2^24 float32 = 67 MB per tensor).

The entropy needs exp(logp) and a clamped copy of logp, i.e. two [n, V] temporaries plus their
product. Materialising them over the whole [B, L, V] logits costs about 2x the logits tensor and
scales with the batch: measured at L=1024, V=50257 float32, 398 MiB of transient at B=1 (one logits
tensor is 196 MiB) and 1576 MiB at B=4, so 6.6 GB at the documented BATCH_SIZE=16 -- which is what
made that setting OOM on a 24 GB card. Gathering only the masked positions and walking them in
chunks of `CHUNK_ELEMS // V` positions bounds the transient to ~3 x 67 MB regardless of B, L and the
masked fraction (measured 69 MiB at B=1, flat at B=4) and computes exactly the same numbers, since
every position's reduction is independent. At V=50257 a chunk is 333 positions, so a full B=16 step
is ~50 iterations -- negligible against one 130M-parameter forward."""


def _local_eager(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """([c, 2] top-2 log-probs, [c] entropy) of gathered fp32 log-probs `g`. The clamp keeps the -inf [MASK]
    column from producing 0 * -inf; the product reuses the log-probs instead of recomputing a log, which is
    why this beats the "fewer passes" entr(exp(g)) form (26.5 vs 22.7 ms at B = 16 on an L40S: the pass count
    is not the bottleneck, the transcendentals are)."""
    top2 = g.topk(2, dim=-1).values
    p = g.exp()
    ent = -(p * g.clamp(min=-1e4)).sum(dim=-1)
    return top2, ent


def _local_fused(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same statistics written for torch.compile: Inductor fuses exp-mul-sum into one reduction
    kernel (18.2 ms at B = 16 against 22.7 eager, profile job 19144668)."""
    top2 = g.topk(2, dim=-1).values
    ent = -(g.exp() * g.clamp(min=-1e4)).sum(dim=-1)
    return top2, ent


_KERNEL = None
_COMPILED_CHUNK_ELEMS = 1 << 24     # fewer, larger launches for the fused kernel (67 MB fp32 transient)


class _FusedWithFallback:
    """Runs the compiled kernel; the first failure of any kind (Triton missing, no C compiler in the
    container, a dynamic-shape bug) switches permanently to the eager kernel and says so once."""

    def __init__(self, compiled):
        self.compiled, self.failed = compiled, False

    def __call__(self, g):
        if not self.failed:
            try:
                return self.compiled(g)
            except Exception as e:  # noqa: BLE001
                self.failed = True
                print(f"features: compiled local kernel failed ({type(e).__name__}: {str(e)[:160]}); eager kernel from now on", file=sys.stderr)
        return _local_eager(g)


def _local_kernel():
    """The fused torch.compile'd kernel (default on CUDA builds of torch that have `compile`), or the eager one
    when MAMBA2PD_COMPILE=0, when torch cannot compile, or after a runtime failure (see _FusedWithFallback)."""
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _local_eager
        if os.environ.get("MAMBA2PD_COMPILE", "1") != "0" and hasattr(torch, "compile") and torch.cuda.is_available():
            try:
                _KERNEL = _FusedWithFallback(torch.compile(_local_fused, dynamic=True))
            except Exception as e:  # noqa: BLE001
                print(f"features: torch.compile unavailable ({e!r}); eager kernel", file=sys.stderr)
    return _KERNEL


def warm_up_local_kernel(device, V: int = 4096) -> float:
    """Run the local-statistics kernel once on a small tensor so that torch.compile (first call: 10-30 s, cached in
    TORCHINDUCTOR_CACHE_DIR afterwards) happens before a timed decode rather than inside it. Returns the seconds spent."""
    import time
    t0 = time.perf_counter()
    g = torch.randn(8, int(V), device=device).log_softmax(-1)
    _local_kernel()(g)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def _chunk_positions(V: int) -> int:
    elems = _COMPILED_CHUNK_ELEMS if isinstance(_local_kernel(), _FusedWithFallback) else int(CHUNK_ELEMS)
    return max(1, elems // max(int(V), 1))


def _local_stats(logp: torch.Tensor, masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """([B, L, 3] top-1 log-prob / margin / entropy, [B, L] top-1 log-prob), at the MASKED positions
    only; unmasked positions are 0 in both.

    Unmasked positions carry no information for the controller (under SUBS their logp is one-hot, so
    the margin is infinite and the entropy 0) and are dropped by every consumer: `Controller.normalise`
    zeroes them after normalisation and `TraceRecorder` stores only `feats[pos]` with pos = the masked
    positions. Computing them anyway cost a full-vocabulary pass over the whole sequence; see
    CHUNK_ELEMS for the memory this saves."""
    B, L, V = logp.shape
    out = torch.zeros(B, L, 3, device=logp.device, dtype=torch.float32)
    top1 = torch.zeros(B, L, device=logp.device, dtype=torch.float32)
    if not bool(masked.any()):
        return out, top1
    rows, cols = masked.nonzero(as_tuple=True)
    n = int(rows.numel())
    kernel = _local_kernel()
    chunk = _chunk_positions(V)
    for s in range(0, n, chunk):
        r, c = rows[s : s + chunk], cols[s : s + chunk]
        top2, ent = kernel(logp[r, c].float())        # the gather is a copy, so the kernel may work in place
        out[r, c, 0] = top2[..., 0]
        out[r, c, 1] = top2[..., 0] - top2[..., 1]
        out[r, c, 2] = ent
        top1[r, c] = top2[..., 0]
    return out, top1


def _masked_top1(logp: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """[B, L] top-1 log-prob at the masked positions, 0 elsewhere (the cheap half of `_local_stats`,
    for the case where only the global group is requested)."""
    B, L, V = logp.shape
    top1 = torch.zeros(B, L, device=logp.device, dtype=torch.float32)
    if not bool(masked.any()):
        return top1
    rows, cols = masked.nonzero(as_tuple=True)
    n = int(rows.numel())
    chunk = max(1, int(CHUNK_ELEMS) // max(int(V), 1))
    for s in range(0, n, chunk):
        r, c = rows[s : s + chunk], cols[s : s + chunk]
        top1[r, c] = logp[r, c].float().max(dim=-1).values
    return top1


def _global_stats(top1: torch.Tensor, masked: torch.Tensor, L: int, step: int, budget: int,
                  prev_commit_count: Optional[torch.Tensor]) -> torch.Tensor:
    """`top1` is [B, L] top-1 log-prob at the masked positions (0 elsewhere), already computed by
    `_local_stats` / `_masked_top1`: every statistic here is over the masked positions of the row, so
    the whole [B, L, V] pass this used to make was a duplicate of that one."""
    B = int(top1.shape[0])
    n_masked = masked.sum(dim=1).float()
    f = 1.0 - n_masked / L
    if torch.is_tensor(step) or torch.is_tensor(budget):      # per-row counters (the continuous sampler)
        b_t = torch.as_tensor(budget, device=f.device, dtype=torch.float32).expand(B) if not torch.is_tensor(budget) or budget.dim() == 0 else budget.to(f.device, torch.float32)
        s_t = torch.as_tensor(step, device=f.device, dtype=torch.float32).expand(B) if not torch.is_tensor(step) or step.dim() == 0 else step.to(f.device, torch.float32)
        steps_left = (b_t - s_t).clamp(min=1)
        steps_left_frac = steps_left / b_t.clamp(min=1)
    else:
        steps_left = max(budget - step, 1)
        steps_left_frac = torch.full_like(f, steps_left / max(budget, 1))
    required = n_masked / (L * steps_left)
    if prev_commit_count is None:
        prev = torch.zeros_like(f)
    else:
        prev = torch.log1p(prev_commit_count.float()) / math.log1p(L)
    conf_m = top1.masked_fill(~masked, 0.0)
    mean_conf = conf_m.sum(dim=1) / n_masked.clamp(min=1)
    min_conf = top1.masked_fill(~masked, float("inf")).min(dim=1).values
    min_conf = torch.where(torch.isinf(min_conf), torch.zeros_like(min_conf), min_conf)
    g = torch.stack([f, steps_left_frac, required, prev, mean_conf, min_conf], dim=-1)   # [B, 6]
    return g.unsqueeze(1).expand(B, int(L), 6)


def _mamba_stats(h_fwd: torch.Tensor, h_bwd: torch.Tensor) -> torch.Tensor:
    hf, hb = h_fwd.float(), h_bwd.float()
    nf = hf.norm(dim=-1).clamp(min=1e-6)
    nb = hb.norm(dim=-1).clamp(min=1e-6)
    ratio = torch.log(nf / nb)
    cos = F.cosine_similarity(hf, hb, dim=-1)
    return torch.stack([ratio, cos], dim=-1)


def _cross_step(logp: torch.Tensor, aux: Optional[dict], prev, prev_commit_count: Optional[torch.Tensor]) -> torch.Tensor:
    B, L, _ = logp.shape
    denom = torch.ones(B, 1, device=logp.device)
    if prev_commit_count is not None:
        denom = prev_commit_count.float().clamp(min=1).unsqueeze(1)
    if prev is None:
        return torch.zeros(B, L, 3, device=logp.device)
    from mamba2pd.policy import kl_to_previous
    kl = kl_to_previous(logp, prev.logp) / denom
    d_f = torch.zeros(B, L, device=logp.device)
    d_b = torch.zeros(B, L, device=logp.device)
    if aux is not None and prev.aux is not None and "h_fwd" in aux and "h_fwd" in prev.aux:
        d_f = (aux["h_fwd"].float() - prev.aux["h_fwd"].float()).norm(dim=-1) / aux["h_fwd"].float().norm(dim=-1).clamp(min=1e-6) / denom
        d_b = (aux["h_bwd"].float() - prev.aux["h_bwd"].float()).norm(dim=-1) / aux["h_bwd"].float().norm(dim=-1).clamp(min=1e-6) / denom
    return torch.stack([kl, d_f, d_b], dim=-1)


def build_features(logp: torch.Tensor, x: torch.Tensor, masked: torch.Tensor, step: int, budget: int,
                   aux: Optional[dict], prev, spec: FeatureSpec, proj: Optional[Projection],
                   prev_commit_count: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return [B, L, spec.dim()] float32 features. The local group (and therefore the row statistics
    of the global group) is computed at the MASKED positions only and is 0 elsewhere; the hidden,
    mamba and cross-step groups are dense because their reductions are over d_model, not the
    vocabulary. Every consumer reads masked positions only (`Controller.normalise` zeroes the rest,
    `TraceRecorder` stores `feats[pos]`), so this changes no number that anything uses; see
    `CHUNK_ELEMS` for why it matters.

    `prev` is the previous StepView (or None); when `prev_commit_count` is None it is read from
    `prev.commit` if available."""
    if prev_commit_count is None and prev is not None and getattr(prev, "commit", None) is not None:
        prev_commit_count = prev.commit.sum(dim=1)
    parts: list[torch.Tensor] = []
    B, L, _ = logp.shape
    masked = masked.bool()
    local = top1 = None
    if spec.local:
        local, top1 = _local_stats(logp, masked)
    elif spec.glob:
        top1 = _masked_top1(logp, masked)
    if spec.hidden and spec.proj_dim > 0:
        if aux is None or "h" not in aux:
            raise ValueError("hidden-state features requested but aux['h'] is missing (attach hooks, see mamba2pd.hooks)")
        if proj is None:
            raise ValueError("hidden-state features need a fitted Projection")
        h = aux["h"].float()                       # [B, L, 3, d]  order: h(N-2), h(N-1), h(N)
        h2, h1, h0 = h[:, :, 0], h[:, :, 1], h[:, :, 2]
        parts += [proj(h2), proj(h1), proj(h0), proj.delta(h1 - h2), proj.delta(h0 - h1)]
    if spec.local:
        parts.append(local)
    if spec.glob:
        parts.append(_global_stats(top1, masked, L, step, budget, prev_commit_count))
    if spec.mamba:
        if aux is not None and "h_fwd" in aux and "h_bwd" in aux:
            parts.append(_mamba_stats(aux["h_fwd"], aux["h_bwd"]))
        else:
            parts.append(torch.zeros(B, L, 2, device=logp.device))
    if spec.cross_step:
        parts.append(_cross_step(logp, aux, prev, prev_commit_count))
    out = torch.cat(parts, dim=-1) if parts else torch.zeros(B, L, 0, device=logp.device)
    assert out.shape[-1] == spec.dim(), (out.shape, spec.dim())
    return out


def make_feature_fn(spec: FeatureSpec, proj: Optional[Projection]) -> Callable:
    """Closure with the signature ControllerPolicy expects: (logp, x, masked, step, budget, aux, prev).

    `fn.needs_prev` tells `sampler.sample` whether the previous step's logp / aux must stay alive: only
    the cross-step group reads them, and keeping them otherwise pins a second [B, L, V] tensor."""
    def fn(logp, x, masked, step, budget, aux, prev):
        return build_features(logp, x, masked, step, budget, aux, prev, spec, proj)
    fn.needs_prev = bool(spec.cross_step)
    return fn
