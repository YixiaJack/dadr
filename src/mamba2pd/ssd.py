"""The SSD dual form of a Mamba-2 scan: how much one position's output depends on another position's input, at
linear cost and only for the pairs asked (docs/01 §3.4b, hypothesis H5).

For one scan of a mamba_ssm Mamba2 layer (ngroups = 1, so B and C are shared by the heads), the output of head h at
position j is y_j = sum_{i <= j} M_h[j, i] x_i with
    M_h[j, i] = (C_j . B_i) * exp(cumA_h[j] - cumA_h[i]) * dt_h[i],   cumA_h[t] = sum_{k <= t} A_h dt_h[k],  A_h < 0,
i.e. the layer is a masked "attention" whose weights come from the selective decay. `pair_dependency` evaluates
|M_h[j, i]| * ||x_i|| averaged over heads for given (source i, target j) pairs: the magnitude of what position i
contributes to position j's output through this scan. Nothing of size L x L is formed. For the reverse scan the
tensors are in flipped coordinates (the reverse branch runs on the flipped sequence), so `dependency_between`
handles both directions and returns a symmetric dependency between two positions.

Inputs come from a forward hook on the scan's `in_proj` (see hooks.AuxCapture with capture_ssd): zxbcdt [B, L, 4156]
for this model (d_inner 1920, d_state 128, 60 heads of 32). The causal conv (kernel 4) and the dt softplus are recomputed
here from the layer's own weights, exactly as mamba_ssm's split path does."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class ScanTensors:
    xnorm: torch.Tensor    # [B, L, H]   ||x_i|| per head (the input written into the state at i)
    B: torch.Tensor        # [B, L, N]
    C: torch.Tensor        # [B, L, N]
    dt: torch.Tensor       # [B, L, H]   softplus(dt + dt_bias)
    cumA: torch.Tensor     # [B, L, H]   cumulative sum of A_h dt_h (<= 0, non-increasing in t)


@torch.no_grad()
def scan_tensors(m, zxbcdt: torch.Tensor) -> ScanTensors:
    """Split a Mamba2 layer's in_proj output (in that scan's coordinates) into the SSD tensors (float32)."""
    d_mlp = (zxbcdt.shape[-1] - 2 * m.d_ssm - 2 * m.ngroups * m.d_state - m.nheads) // 2
    _, _, _, xBC, dt = torch.split(zxbcdt, [d_mlp, d_mlp, m.d_ssm, m.d_ssm + 2 * m.ngroups * m.d_state, m.nheads], dim=-1)
    Bn, L, _ = xBC.shape
    w = m.conv1d.weight                                           # [d, 1, k]
    k = w.shape[-1]
    xBC = F.conv1d(xBC.transpose(1, 2).float(), w.float(), m.conv1d.bias.float(), padding=k - 1,
                   groups=w.shape[0])[..., :L].transpose(1, 2)
    xBC = F.silu(xBC)
    if m.ngroups != 1:
        raise ValueError("ssd.scan_tensors assumes ngroups = 1 (B and C shared by the heads)")
    x, Bm, Cm = torch.split(xBC, [m.d_ssm, m.d_state, m.d_state], dim=-1)
    xnorm = x.view(Bn, L, m.nheads, m.headdim).norm(dim=-1)
    dt = F.softplus(dt.float() + m.dt_bias.float())
    A = -torch.exp(m.A_log.float())
    cumA = torch.cumsum(dt * A, dim=1)
    return ScanTensors(xnorm=xnorm, B=Bm, C=Cm, dt=dt, cumA=cumA)


@torch.no_grad()
def pair_dependency(t: ScanTensors, b: int, src: torch.Tensor, dst: torch.Tensor, use_xnorm: bool = True) -> torch.Tensor:
    """mean_h |M_h[dst, src]| * ||x_src||_h for pairs (src <= dst, scan order) of row b; 0 where src > dst.
    use_xnorm=False drops the ||x_src|| factor (the bare dual-form weight)."""
    cb = (t.C[b, dst] * t.B[b, src]).sum(-1)                                  # [n]
    decay = torch.exp((t.cumA[b, dst] - t.cumA[b, src]).clamp(max=0.0))       # [n, H]
    w = (cb[:, None] * decay * t.dt[b, src]).abs()                            # [n, H]
    if use_xnorm:
        w = w * t.xnorm[b, src]
    return torch.where(src <= dst, w.mean(-1), torch.zeros_like(cb))


@torch.no_grad()
def directed_dependency(fwd: ScanTensors, rev: ScanTensors, b: int, src: torch.Tensor, dst: torch.Tensor, L: int,
                        use_xnorm: bool = True) -> torch.Tensor:
    """What position src contributes to position dst's output (sequence coordinates): through the forward scan when
    src < dst, through the reverse scan (flipped coordinates) when src > dst."""
    d_f = pair_dependency(fwd, b, src, dst, use_xnorm)
    d_r = pair_dependency(rev, b, (L - 1) - src, (L - 1) - dst, use_xnorm)
    return torch.where(src < dst, d_f, d_r)


@torch.no_grad()
def dependency_between(fwd: ScanTensors, rev: ScanTensors, b: int, a: torch.Tensor, c: torch.Tensor, L: int) -> torch.Tensor:
    """Symmetric dependency between positions a and c (sequence coordinates) of row b: what the left one contributes to
    the right one through the forward scan plus what the right one contributes to the left one through the reverse scan
    (whose tensors are in flipped coordinates)."""
    lo, hi = torch.minimum(a, c), torch.maximum(a, c)
    d_f = pair_dependency(fwd, b, lo, hi)
    d_r = pair_dependency(rev, b, (L - 1) - hi, (L - 1) - lo)
    return d_f + d_r


def distance_conflict(min_dist: int):
    """Dependency function of the distance gate: 1 where |a - c| < min_dist (the pair conflicts), else 0."""
    def dep(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return ((a - c).abs() < min_dist).float()
    return dep


def ssd_dependency(fwd: ScanTensors, rev: ScanTensors, b: int, L: int):
    """Dependency function of the SSD gate for row b: dependency_between on sequence coordinates."""
    def dep(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return dependency_between(fwd, rev, b, a, c, L)
    return dep


def _dep_matrix(dep, pos: torch.Tensor) -> torch.Tensor:
    """Symmetric [n, n] dependency matrix of the positions `pos` on the CPU (one device sync)."""
    n = pos.numel()
    d = torch.zeros(n, n, device=pos.device)
    if n > 1:
        ii, jj = torch.triu_indices(n, n, offset=1, device=pos.device)
        vals = dep(pos[ii], pos[jj]).to(d.dtype)
        d[ii, jj] = vals
        d[jj, ii] = vals
    return d.cpu()


@torch.no_grad()
def gate_candidates(dep, cand: torch.Tensor, score: torch.Tensor, delta: float, keep_min: int = 1,
                    pool: Optional[torch.Tensor] = None, pool_score: Optional[torch.Tensor] = None,
                    pool_cap: int = 64, refill_n: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy dependency gating of one row's commit candidates. `dep(a, c)` returns the dependency of position pairs
    (sequence coordinates). Walk the candidates in descending score and keep one unless its dependency with an already
    kept candidate exceeds `delta`; the first `keep_min` always pass (progress). Returns (keep mask over `cand`,
    refill positions): with a `pool` of other masked positions and their scores, deferred candidates are replaced by
    the best-scored pool positions (among the top `pool_cap`) that do not conflict with the kept set, so the commit
    count is unchanged (the gate then changes WHICH positions are filled in parallel, not how many); `refill_n` caps
    the refills (default: one per deferred candidate). The greedy walks run on the CPU over one dependency matrix each
    (two device syncs per row at most), so the gate's cost does not scale with the number of candidates in syncs."""
    n = cand.numel()
    dev = cand.device
    keep = torch.zeros(n, dtype=torch.bool)
    refill = cand[:0]
    if n == 0:
        return keep.to(dev), refill
    if n == 1:
        keep[0] = True
        kept_idx = [0]
    else:
        d = _dep_matrix(dep, cand)
        order = torch.argsort(score.cpu(), descending=True).tolist()
        kept_idx = []
        for r, o in enumerate(order):
            if r < keep_min or not kept_idx or float(d[o, kept_idx].max()) <= delta:
                keep[o] = True
                kept_idx.append(o)
    missing = n - len(kept_idx) if refill_n is None else int(refill_n)   # explicit count: the caller passes the kept set as cand
    if missing > 0 and pool is not None and pool.numel() > 0:
        k = min(pool.numel(), pool_cap)
        top = pool[pool_score.topk(k).indices]
        kept_pos = cand[keep.to(dev)]
        allpos = torch.cat([kept_pos, top])
        d = _dep_matrix(dep, allpos)                      # kept block first, then the pool in score order
        nk = kept_pos.numel()
        chosen: list[int] = list(range(nk))
        extra: list[int] = []
        for q in range(nk, allpos.numel()):
            if len(extra) >= missing:
                break
            if not chosen or float(d[q, chosen].max()) <= delta:
                chosen.append(q)
                extra.append(q)
        refill = allpos[extra] if extra else cand[:0]
    return keep.to(dev), refill


@torch.no_grad()
def dependency_quantiles(fwd: ScanTensors, rev: ScanTensors, b: int, positions: torch.Tensor, L: int,
                         max_dist: int = 64, n_pairs: int = 4096, generator: Optional[torch.Generator] = None) -> dict:
    """Quantiles of the symmetric dependency over random pairs of `positions` (within `max_dist`) of row b, for
    calibrating `delta`; also the mean by distance bucket."""
    n = positions.numel()
    if n < 2:
        return {}
    g = generator or torch.Generator().manual_seed(0)
    ia = torch.randint(0, n, (n_pairs,), generator=g)
    ib = torch.randint(0, n, (n_pairs,), generator=g)
    a, c = positions[ia.to(positions.device)], positions[ib.to(positions.device)]
    ok = (a != c) & ((a - c).abs() <= max_dist)
    a, c = a[ok], c[ok]
    if a.numel() == 0:
        return {}
    d = dependency_between(fwd, rev, b, a, c, L)
    dist = (a - c).abs().float()
    out = {f"q{q}": float(torch.quantile(d, q / 100)) for q in (50, 75, 90, 95, 99)}
    for lo, hi in ((1, 1), (2, 4), (5, 16), (17, 64)):
        m = (dist >= lo) & (dist <= hi)
        if bool(m.any()):
            out[f"mean_dist{lo}-{hi}"] = float(d[m].mean())
    return out
