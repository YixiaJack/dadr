"""Budgeted masked-diffusion sampling with a pluggable commit policy.

`forward(x, t)` is the frozen denoiser: token ids x [B, L] (mask_index where masked) and the masked
fraction t [B, 1] in, log-probabilities [B, L, V] out (SUBS parameterization: the mask token is at
-inf and unmasked positions are one-hot on their token). It may instead return `(logp, aux)` where
`aux` is a dict of extra tensors (hidden states from forward hooks, see mamba2pd.hooks); the loop
passes `aux` through to the policy and the recorder untouched.

The loop is model-agnostic: the same code drives a DiffMamba, an MDLM Transformer, or a fake model in
tests. It can start from a partially committed `State` (resume), so the same function is the reference
sampler, the trace collector, the expert continuation used for relabelling (mamba2pd.expert), the
DAgger roll-in and the outerloop benchmark. The benchmark path (no init, no recorder, plain logp) is
unchanged from the original implementation.

Step semantics: `step` runs 0..budget-1 *within this call* and `budget` is this call's budget, so the
uniform schedule and the budget-aware controller see "steps left" correctly after a resume; the
absolute step index of the trajectory is `abs_step = init.step + step` and is only recorded.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
import math
from typing import Any, Callable, Optional, Protocol

import torch

from mamba2pd.policy import Policy


@dataclass
class State:
    """A partially committed batch: `x` holds token ids, mask_index where still masked."""
    x: torch.Tensor                  # [B, L] long
    step: int = 0                    # absolute step index at which this state was reached
    budget: int = 0                  # budget of the trajectory that produced it (informational)

    def masked(self, mask_index: int) -> torch.Tensor:
        return self.x == mask_index

    def committed_fraction(self, mask_index: int) -> torch.Tensor:
        return 1.0 - self.masked(mask_index).float().mean(dim=1)


@dataclass
class StepView:
    """Everything a recorder or a policy may want to see about one step, taken *before* the commit
    is written to x (the pre-commit state). `commit` is the final commit mask including the sampler's
    progress guarantee and the forced last-step dump; `forced` marks positions committed by those
    two rules rather than by the policy.

    `policy_ran` is False at the last step of the budget, where the sampler force-commits every
    remaining position without calling `policy.select`; `policy_choice` and `extras` are then None
    rather than the previous step's tensors, and a consumer reading a policy's `last_*` attributes
    (a ControllerPolicy's `last_probs`, say) must key on this flag for the same reason."""
    logp: Optional[torch.Tensor]     # [B, L, V] (None on the lightened `prev` view, see needs_prev)
    x: torch.Tensor                  # [B, L] pre-commit token ids
    masked: torch.Tensor             # [B, L] bool, pre-commit
    step: int                        # step within this call (0-based)
    abs_step: int                    # init.step + step
    budget: int                      # budget of this call
    pred: torch.Tensor               # [B, L] token proposals: argmax (temperature 0) or the per-row draw (see configure_sampling)
    commit: torch.Tensor             # [B, L] bool
    forced: torch.Tensor             # [B, L] bool
    aux: Optional[dict] = None       # hidden states etc. from the forward, if any
    prev_commit_count: Optional[torch.Tensor] = None   # [B] long, |C_{t-1}| (0 at the first step)
    policy_choice: Optional[torch.Tensor] = None       # [B] long, set by Mixture (0 expert, 1 learner)
    extras: Optional[torch.Tensor] = None              # [B, L] bool, set by FloorPlusExtras (locks above the floor)
    policy_ran: bool = True          # False at the hard-budget dump, where the sampler never called policy.select
    conf: Optional[torch.Tensor] = None   # [B, L] log-probability of the proposal under the model (the ranking score)

    @property
    def batch_size(self) -> int:
        return self.x.shape[0]

    @property
    def length(self) -> int:
        return self.x.shape[1]

    def committed_fraction(self) -> torch.Tensor:
        return 1.0 - self.masked.float().mean(dim=1)

    def steps_left(self) -> int:
        return self.budget - self.step


class Recorder(Protocol):
    def on_step(self, view: StepView) -> None: ...
    def on_end(self, tokens: torch.Tensor, nfe: int) -> None: ...


@dataclass
class SampleResult:
    tokens: torch.Tensor           # [B, L] final token ids (no masks)
    nfe: int                       # forward passes actually used
    commits_per_step: list[int] = field(default_factory=list)
    nfe_per_row: Optional[torch.Tensor] = None   # [B] long: the step at which each row finished (+1)
    passes_per_row: Optional[torch.Tensor] = None  # [B] long, sample_continuous: policy passes per row (= nfe_per_row
                                                   # unless seq_within, whose extra in-pass forwards nfe_per_row adds)
    gibbs_stats: Optional[dict] = None   # sample_continuous with gibbs_passes: redraws, changed, rejected (_gibbs_sweep)


def _unpack_forward(out: Any) -> tuple[torch.Tensor, Optional[dict]]:
    if isinstance(out, tuple):
        logp, aux = out[0], out[1]
        return logp, aux
    return out, None


def needs_prev(policy: Policy, recorder: Optional[Recorder] = None) -> bool:
    """Does anything in this run read the previous step's `logp` / `aux`?

    Only KLASS (the cross-step KL rule) and the `cross_step` feature group do. Keeping the previous
    StepView alive otherwise pins a second [B, L, V] log-probability tensor (3.3 GB at B=16, L=1024,
    V=50257) while the next forward allocates its own, for nothing. Policies and recorders declare
    `needs_prev`; the base `Policy` says True, so a policy that does not declare keeps the old
    behaviour and only the ones this package ships opt out."""
    p = getattr(policy, "needs_prev", True)
    r = getattr(recorder, "needs_prev", False)
    return bool(p() if callable(p) else p) or bool(r() if callable(r) else r)


def _light_view(view: "StepView") -> "StepView":
    """The same step with the two big tensors dropped: everything a policy or a feature builder reads
    off `prev` without the cross-step group (`prev.commit`, `prev.prev_commit_count`) survives."""
    return replace(view, logp=None, aux=None)

# ---- token proposals ---------------------------------------------------------------------------------
_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "rank_noise": 0.0, "floor_by": "extra", "top_k": 0,
             "floor_mode": "spread", "floor_rate": 8, "block_mode": "off", "block_len": 0, "block_origin": 0,
             "block_time": "block", "eos_last": False, "eos_id": 50256, "conf_source": "draw", "min_p": 0.0}


def configure_sampling(temperature: float = 0.0, top_p: float = 1.0, seed: int = 0, rank_noise: float = 0.0,
                       floor_by: str = "extra", top_k: int = 0, floor_mode: str = "spread", floor_rate: int = 8,
                       block_mode: str = "off", block_len: int = 0, block_origin: int = 0, block_time: str = "block",
                       eos_last: bool = False, eos_id: int = 50256, conf_source: str = "draw", min_p: float = 0.0) -> dict:
    """Process-wide decoding rule for every `sample()` call. The reference sampler, the expert
    continuations that label traces, the DAgger roll-ins and the benchmark must all draw tokens the same
    way, or the labels describe a different decoder than the one deployed, so it is one setting per
    process rather than an argument threaded through every policy and recorder.

    temperature 0 (default) = greedy: the argmax token, the original behaviour. Otherwise each masked
    position's token is drawn from softmax(logp / temperature) restricted to the top-p nucleus, with
    Gumbel-max noise keyed by the row's current tokens (`_row_key`), so the draw is a function of the
    state alone: the same state produces the same token whatever batch it sits in and whatever step it is
    reached at, which is what the D0 check and the expert relabelling need.

    rank_noise > 0 adds Gumbel noise of that scale to the ranking score the confidence-ordered policies
    (fixed, uniform, the schedule floor) sort by -- MaskGIT's trick against filling the sequence with the
    most generic tokens first -- without touching the confidence that threshold rules compare. The scale
    interpolates between confidence order (0) and uniformly random order (large, e.g. 1e6: the confidence
    is then negligible against the noise, which makes FixedRate(p) the MDLM-style random-order sampler
    `policy.RandomOrder(p)` in distribution), still state-keyed, so the expert E_p of the whole pipeline
    can be made random-order by this one setting.

    top_k > 0 restricts every draw to the k most probable tokens before top-p is applied (top-k AND top-p). The
    exact top-p nucleus of this model is thousands of tokens wide at the first steps (median 5,589 at step 0, docs/06),
    which costs a sorted top-16,384 or a full sort per position there; top_k = 4096 makes the proposal step a flat
    ~30 ms at B = 16 at the price of truncating those flat heads.

    floor_mode sets how many positions the schedule floor of policy.FloorPlusExtras commits per step: "spread"
    (ceil(remaining / steps_left): the uniform schedule, which turns extra locks into a smaller floor and never
    finishes a row before the budget) or "rate" (min(floor_rate, remaining): the reference sampler's own rate, so every
    extra lock shortens the run by 1 / floor_rate of a step and the run ends when nothing is left).

    floor_by sets how policy.FloorPlusExtras ranks the schedule floor: "extra" (default; the controller's scores,
    the released TraceLock's semantics) or "rank" (the sampler's own order, so that a random-order reference keeps
    its order in deployment and the controller only adds extras).

    block_mode / block_len / block_origin: block-wise (semi-autoregressive) decoding, docs/01 Phase 3. Blocks of
    block_len positions are aligned to block_origin (the prompt length); a row's current block is the block holding
    its first masked position at or after block_origin, and only that block's positions may be committed. "window":
    the denoiser is unchanged (full bidirectional forward, later blocks present as masks); "blockar": the DiffuMamba
    paper's Block-AR inference -- the frozen DiffuMamba runs its reverse scans inside each block and sees committed
    blocks with clean t (diffumamba_adapter.FrozenDiffuMamba reads this config), which equals the cached Block-AR
    computation at the current block. The window is applied in `sample` / `sample_continuous` for every policy
    (including the E_p expert used for relabelling): the policy is handed the window as its masked set and the full
    masked set as `full_masked` (the controller builds its features from the full state), the commit is restricted
    to the window and the progress guarantee picks inside it. block_time ("blockar" only): "block" = per-position t, clean
    on committed blocks (the cacheable Block-AR computation); "row" = the row's masked fraction as one scalar, as in
    training, keeping only the block-restricted reverse scans (for models fine-tuned with a scalar t, e.g. the SFT model).

    eos_last: rank proposals of `eos_id` after every other masked position (LLaDA's EOS-confidence fix for EOS-padded SFT
    models under confidence order); the confidence that threshold rules compare is unchanged.

    conf_source sets which log-probability sampled decoding hands the policies as `conf` (and ranks by): "draw" (default)
    the drawn token's, so a position is selected after looking at its own draw (the LCR rule of the literature, which
    biases the committed tokens toward high-probability draws); "top1" the position's top-1 log-probability, a property
    of its distribution alone, so the selection is independent of the draw (TPP: pick the positions, then commit their
    draws). The committed token is the draw either way; greedy decoding is unaffected (draw = argmax).
    min_p > 0 (min-p truncation, Nguyen et al. 2024): a draw keeps only tokens with probability >= min_p x the top token's,
    applied together with top-k / top-p; it needs top_k > 0 (the candidates are the top-k)."""
    if temperature < 0:
        raise ValueError("temperature must be >= 0 (0 = greedy)")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if rank_noise < 0:
        raise ValueError("rank_noise must be >= 0")
    if floor_by not in ("extra", "rank"):
        raise ValueError("floor_by must be 'extra' (the floor ranked by the extra policy's scores) or 'rank' (by the sampler's order)")
    if top_k < 0:
        raise ValueError("top_k must be >= 0 (0 = off)")
    if floor_mode not in ("spread", "rate"):
        raise ValueError("floor_mode must be 'spread' (ceil(remaining / steps_left)) or 'rate' (min(floor_rate, remaining))")
    if floor_rate < 1:
        raise ValueError("floor_rate must be >= 1")
    if block_mode not in ("off", "window", "blockar"):
        raise ValueError("block_mode must be 'off', 'window' or 'blockar'")
    if (block_mode != "off") != (int(block_len) > 0):
        raise ValueError("block_len > 0 goes with block_mode 'window' / 'blockar' and block_len 0 with 'off'")
    if block_origin < 0:
        raise ValueError("block_origin must be >= 0")
    if block_time not in ("block", "row"):
        raise ValueError("block_time must be 'block' or 'row'")
    if not 0 <= min_p < 1:
        raise ValueError("min_p must be in [0, 1)")
    if min_p > 0 and top_k <= 0:
        raise ValueError("min_p needs top_k > 0 (the draw is over the top-k candidates)")
    if conf_source not in ("draw", "top1"):
        raise ValueError("conf_source must be 'draw' (the drawn token's log-probability) or 'top1' (the distribution's)")
    _SAMPLING.update(temperature=float(temperature), top_p=float(top_p), seed=int(seed), rank_noise=float(rank_noise),
                     floor_by=str(floor_by), top_k=int(top_k), floor_mode=str(floor_mode), floor_rate=int(floor_rate),
                     block_mode=str(block_mode), block_len=int(block_len), block_origin=int(block_origin),
                     block_time=str(block_time), eos_last=bool(eos_last), eos_id=int(eos_id), conf_source=str(conf_source),
                     min_p=float(min_p))
    return sampling_config()


def block_window(masked: torch.Tensor, block_len: Optional[int] = None, origin: Optional[int] = None) -> Optional[torch.Tensor]:
    """The positions each row may commit under block-wise decoding (None when block decoding is off): the masked
    positions of the block that holds the row's first masked position at or after `origin`; blocks are
    `block_len` wide and aligned to `origin`. A row without masks there gets an empty window."""
    G = int(_SAMPLING["block_len"] if block_len is None else block_len)
    if G <= 0:
        return None
    o = int(_SAMPLING["block_origin"] if origin is None else origin)
    B, L = masked.shape
    pos = torch.arange(L, device=masked.device)
    gen = masked & (pos >= o)
    has = gen.any(dim=1)
    first = torch.where(has, gen.to(torch.int8).argmax(dim=1), torch.full_like(has, o, dtype=torch.long))
    start = o + torch.div(first - o, G, rounding_mode="floor") * G
    return gen & (pos[None] >= start[:, None]) & (pos[None] < (start + G)[:, None]) & has[:, None]


def block_time(x: torch.Tensor, mask_index: int, eps: float, block_len: Optional[int] = None,
               origin: Optional[int] = None) -> torch.Tensor:
    """Per-position t [B, L] of Block-AR inference: clean (eps) on the prompt and the committed blocks, the masked
    fraction of the current block on the current block and after it (later blocks cannot reach the current block,
    so their t only shapes their own outputs)."""
    G = int(_SAMPLING["block_len"] if block_len is None else block_len)
    o = int(_SAMPLING["block_origin"] if origin is None else origin)
    masked = x == mask_index
    win = block_window(masked, G, o)
    B, L = x.shape
    pos = torch.arange(L, device=x.device)
    gen = masked & (pos >= o)
    has = gen.any(dim=1)
    first = torch.where(has, gen.to(torch.int8).argmax(dim=1), torch.full_like(has, L, dtype=torch.long))
    start = torch.where(has, o + torch.div(first - o, G, rounding_mode="floor") * G, torch.full_like(first, L))
    in_block = (pos[None] >= start[:, None]) & (pos[None] < (start + G).clamp(max=L)[:, None])
    t_cur = (win.sum(dim=1).float() / in_block.sum(dim=1).clamp(min=1).float()).clamp(eps, 1.0)
    t = torch.full((B, L), float(eps), device=x.device)
    t = torch.where(pos[None] >= start[:, None], t_cur[:, None].expand(B, L), t)
    # later blocks are fully masked: t = 1 (their outputs cannot reach the current block, but features read them)
    return torch.where(pos[None] >= (start + G)[:, None], torch.ones_like(t), t)


def sampling_config() -> dict:
    return dict(_SAMPLING)


def _row_key(row: torch.Tensor, seed: int) -> int:
    """Seed for one row's draws: a hash of its current token ids and the global sampling seed."""
    digest = hashlib.blake2b(row.detach().to("cpu", torch.int64).numpy().tobytes(), digest_size=8,
                             key=int(seed).to_bytes(8, "little", signed=False)).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF


_NUCLEUS_K = 4096   # candidates examined before the exact full-sort fallback for a top-p nucleus (result independent of K)

_M64 = (1 << 64) - 1


def _i64(c: int) -> int:
    return c - (1 << 64) if c >= (1 << 63) else c


_H1, _H2, _H3 = _i64(0x9E3779B97F4A7C15), _i64(0xBF58476D1CE4E5B9), _i64(0x94D049BB133111EB)
_MASK63 = (1 << 63) - 1


def _hash_uniform(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, salt: int) -> torch.Tensor:
    """Uniform numbers in (0, 1), float32, from a splitmix64-style mix of three int64 tensors (broadcast) and a salt.
    Pure function of its inputs, so a draw keyed by (state key, position, token id) is the same in any batch, on
    any device and whichever code path computes it. int64 arithmetic wraps; the mask keeps shifts logical."""
    z = a * _H1 + b * _H2 + c * _H3 + int(salt) * 0x632BE59BD9B4E019
    z = z & _MASK63
    z = ((z ^ (z >> 30)) * _H2) & _MASK63
    z = ((z ^ (z >> 27)) * _H3) & _MASK63
    z = z ^ (z >> 31)
    return ((z & 0xFFFFFF).to(torch.float32) + 0.5) / float(1 << 24)


def _gumbel_hash(a, b, c, salt: int) -> torch.Tensor:
    u = _hash_uniform(a, b, c, salt)
    return -torch.log(-torch.log(u))


def _topk_draw(lp_v: torch.Tensor, lp_i: torch.Tensor, c: torch.Tensor, keys: torch.Tensor, T: float, top_p: float):
    """Gumbel-max draw among sorted candidates (lp_v / lp_i: [n, K] log-probs and token ids, descending) restricted
    to the top-p prefix; returns (draw [n], short [n] = the top-K mass did not reach top_p, so the nucleus is wider)."""
    lp_v = lp_v.float()
    probs = lp_v.exp()
    cum = probs.cumsum(dim=-1)
    keep = (cum - probs) < top_p                        # the prefix up to and including the token that reaches top_p
    if _SAMPLING["min_p"] > 0:                          # min-p: p >= min_p * p_max (the first candidate is the top token)
        keep = keep & (lp_v >= lp_v[:, :1] + math.log(_SAMPLING["min_p"]))
    cand = (lp_v / T).masked_fill(~keep, float("-inf"))
    g = _gumbel_hash(keys[:, None], c[:, None], lp_i, 2)
    pick = (cand + g).argmax(dim=-1)
    return lp_i.gather(1, pick.unsqueeze(-1)).squeeze(-1), cum[:, -1] < top_p


_NUCLEUS_K2 = 16384  # second stage of the exact path (covers every position of this model at every step, docs/06)


def _nucleus_draw(logp: torch.Tensor, r: torch.Tensor, c: torch.Tensor, keys: torch.Tensor, T: float, top_p: float,
                  top_k: int = 0) -> torch.Tensor:
    """One token per masked position (r, c) of logp [B, L, V], sampled from the tempered top-p nucleus by Gumbel-max
    with per-(state key, position, token id) hash noise. top_k > 0: the candidates are exactly the top-k tokens
    (top-k AND top-p; one topk, no fallback). top_k = 0 (exact top-p): the nucleus is looked for inside the top-K
    tokens (K = _NUCLEUS_K), the positions whose top-K mass falls short of top_p are redone on the top-K2, and the
    rare rest with a full sort. Because the noise is keyed by token id, every stage draws the same token whenever the
    nucleus fits in its candidates, so the exact path's result does not depend on K / K2."""
    B, L, V = logp.shape
    n = r.numel()
    K = min(int(top_k) if top_k > 0 else _NUCLEUS_K, V)
    if n * 2 < B * L:                                   # few masked positions: gather them, then topk
        top_v, top_i = logp[r, c].topk(K, dim=-1)
    else:                                               # most positions masked: topk the whole tensor, then index
        tv, ti = logp.topk(K, dim=-1)
        top_v, top_i = tv[r, c], ti[r, c]
        del tv, ti
    draw, short = _topk_draw(top_v, top_i, c, keys, T, top_p)
    if top_k > 0 or K >= V or not bool(short.any()):
        return draw
    idx = short.nonzero(as_tuple=True)[0]               # stage 2: a wider topk on the flat positions only
    K2 = min(_NUCLEUS_K2, V)
    lp_s = logp[r[idx], c[idx]]
    d2, short2 = _topk_draw(*lp_s.topk(K2, dim=-1), c[idx], keys[idx], T, top_p)
    draw[idx] = d2
    if K2 >= V or not bool(short2.any()):
        return draw
    j = short2.nonzero(as_tuple=True)[0]                # stage 3: the exact full sort for whatever is still wider
    lp_j = lp_s[j].float()
    sp, si = lp_j.sort(dim=-1, descending=True)
    p_j = sp.exp()
    drop = torch.zeros_like(lp_j, dtype=torch.bool).scatter(1, si, (p_j.cumsum(dim=-1) - p_j) >= top_p)
    g = _gumbel_hash(keys[idx[j], None], c[idx[j], None], torch.arange(V, device=logp.device)[None, :], 2)
    draw[idx[j]] = ((lp_j / T).masked_fill(drop, float("-inf")) + g).argmax(dim=-1)
    return draw


def _full_draw(lp: torch.Tensor, c: torch.Tensor, keys: torch.Tensor, T: float) -> torch.Tensor:
    """top_p = 1: the exact draw over the whole vocabulary (lp [n, V] at the masked positions), same hash noise."""
    V = lp.shape[-1]
    out = torch.empty(lp.shape[0], dtype=torch.long, device=lp.device)
    chunk = max(1, (1 << 24) // V)                      # [chunk, V] noise at a time
    for s in range(0, lp.shape[0], chunk):
        sl = slice(s, s + chunk)
        g = _gumbel_hash(keys[sl, None], c[sl, None], torch.arange(V, device=lp.device)[None, :], 2)
        out[sl] = (lp[sl].float() / T + g).argmax(dim=-1)
    return out


def sampling_probs(lp: torch.Tensor, out_dtype=torch.float32, chunk_rows: int = 512) -> torch.Tensor:
    """The distribution `_propose` draws a token from, for each row of `lp` ([n, V] log-probabilities at masked
    positions): one-hot on the argmax under greedy decoding (temperature 0), else softmax(lp / T) restricted to the
    top-k tokens (if top_k > 0) and then to the top-p nucleus of the untempered probabilities -- exactly the
    candidate set and weights of `_nucleus_draw` / `_full_draw`. Rank noise does not enter: it orders positions,
    not tokens. Returns [n, V] in `out_dtype` (dense; callers keep n small or the dtype half)."""
    T, top_p, top_k = _SAMPLING["temperature"], _SAMPLING["top_p"], int(_SAMPLING["top_k"])
    n, V = lp.shape
    out = torch.zeros(n, V, dtype=out_dtype, device=lp.device)
    if n == 0:
        return out
    if T <= 0:
        out.scatter_(1, lp.argmax(dim=-1, keepdim=True), 1.0)
        return out
    for s0 in range(0, n, chunk_rows):
        g = lp[s0 : s0 + chunk_rows].float()
        if top_p >= 1.0 and top_k <= 0:
            out[s0 : s0 + chunk_rows] = torch.softmax(g / T, dim=-1).to(out_dtype)
            continue
        K = min(top_k, V) if top_k > 0 else V
        sv, si = g.topk(K, dim=-1)                                   # descending
        if top_p < 1.0:
            probs = sv.exp()
            keep = (probs.cumsum(dim=-1) - probs) < top_p
        else:
            keep = torch.ones_like(sv, dtype=torch.bool)
        w = torch.softmax((sv / T).masked_fill(~keep, float("-inf")), dim=-1)
        out[s0 : s0 + chunk_rows].scatter_(1, si, w.to(out_dtype))
    return out


def _propose(logp: torch.Tensor, x: torch.Tensor, masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred, conf, rank = _propose_raw(logp, x, masked)
    if _SAMPLING["eos_last"]:
        eos = masked & (pred == int(_SAMPLING["eos_id"]))
        if bool(eos.any()):
            rank = rank.masked_fill(eos, -1e9) + torch.where(eos, conf, torch.zeros_like(conf)).to(rank.dtype)
    return pred, conf, rank


def _propose_raw(logp: torch.Tensor, x: torch.Tensor, masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-position proposals, their log-probability under the model and the ranking score (the same
    log-probability plus `rank_noise` Gumbel noise). Greedy: the argmax and the top-1 log-probability. Sampling: a
    Gumbel-max draw per masked position from logp / T on the top-p nucleus; the returned log-probability is that of
    the drawn token under the untempered model, so confidence thresholds keep their meaning. Unmasked positions keep
    their token. All noise is a hash of (the row's state key, position, token id) -- see _hash_uniform -- so a draw
    depends on the state only, never on the batch it sits in."""
    T, top_p, seed, rn = _SAMPLING["temperature"], _SAMPLING["top_p"], _SAMPLING["seed"], _SAMPLING["rank_noise"]
    top_k = int(_SAMPLING["top_k"])
    if T <= 0 and rn <= 0:
        conf, pred = logp.max(dim=-1)
        return pred, conf, conf
    pred = logp.argmax(dim=-1)
    conf = logp.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
    rank = conf.clone()
    r, c = masked.nonzero(as_tuple=True)
    if r.numel() == 0:
        return pred, conf, rank
    keys_row = torch.tensor([_row_key(x[b], seed) for b in range(x.shape[0])], dtype=torch.int64, device=logp.device)
    keys = keys_row[r]
    if rn > 0:                                          # ranking noise, independent of T (salt 1)
        rank[r, c] = (conf[r, c].float() + rn * _gumbel_hash(keys, c, torch.zeros_like(c), 1)).to(rank.dtype)
    if T <= 0:
        return pred, conf, rank
    if top_p < 1.0 or top_k > 0:
        draw = _nucleus_draw(logp, r, c, keys, T, top_p, top_k)
    else:
        draw = _full_draw(logp[r, c], c, keys, T)
    pred[r, c] = draw
    if _SAMPLING["conf_source"] == "top1":            # TPP: conf / rank stay the top-1 log-probability, blind to the draw
        return pred, conf, rank
    new_conf = logp[r, c, draw].to(conf.dtype)
    rank[r, c] = rank[r, c] - conf[r, c] + new_conf    # keep the noise, move it onto the drawn token's score
    conf[r, c] = new_conf
    return pred, conf, rank

@torch.no_grad()
def sample(
    forward: Callable[[torch.Tensor, torch.Tensor], Any],
    policy: Policy,
    *,
    batch_size: int = 1,
    length: int = 1024,
    mask_index: int,
    budget: int,
    device: torch.device | str = "cpu",
    init: Optional[State] = None,
    recorder: Optional[Recorder] = None,
    generator: Optional[torch.Generator] = None,
) -> SampleResult:
    """Decode `batch_size` sequences of `length` tokens in at most `budget` forward passes, or continue
    the partially committed batch `init` for at most `budget` more forward passes.

    Each step: one forward pass, token proposals (`_propose`), the policy picks a commit set among the masked
    positions, every row with masks left commits at least its most confident position, and the
    last step of the budget commits everything that remains (the sampler never returns masks)."""
    if init is not None:
        x = init.x.to(device).clone()
        base_step = int(init.step)
        batch_size, length = x.shape
    else:
        x = torch.full((batch_size, length), mask_index, dtype=torch.long, device=device)
        base_step = 0
    nfe = 0
    commits: list[int] = []
    keep_prev = needs_prev(policy, recorder)
    prev_view: Optional[StepView] = None
    prev_commit_count = torch.zeros(batch_size, dtype=torch.long, device=device)
    finished_at = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    for step in range(budget):
        masked = x == mask_index
        if not bool(masked.any()):
            break
        t = masked.float().mean(dim=1, keepdim=True)
        logp, aux = _unpack_forward(forward(x, t))
        nfe += 1
        pred, conf, rank = _propose(logp, x, masked)
        ran = step != budget - 1
        win = block_window(masked)
        elig = masked if win is None else win
        if not ran:
            commit = masked.clone()
            forced = masked.clone()
        else:
            extra_kw = {} if win is None else {"full_masked": masked}
            commit = policy.select(logp, x, elig, step, budget, aux=aux, prev=prev_view, generator=generator,
                                   conf=conf, pred=pred, rank=rank, **extra_kw) & elig
            stuck = elig.any(dim=1) & ~commit.any(dim=1)
            forced = torch.zeros_like(commit)
            if bool(stuck.any()):
                # the progress guarantee: the most confident proposal of each stuck row (inside its block)
                ranking = conf.masked_fill(~elig, float("-inf"))
                rows = stuck.nonzero(as_tuple=True)[0]
                cols = ranking[rows].argmax(dim=1)
                commit[rows, cols] = True
                forced[rows, cols] = True
        # At the dump step the policy was never consulted, so `last_choice` / `last_extras` (and a
        # ControllerPolicy's `last_probs`) still describe the PREVIOUS step's state. Reporting them
        # here would attribute a decision over a different position set to this state, so the view
        # says so once, at the source, instead of every consumer re-deriving `step < budget - 1`.
        view = StepView(
            logp=logp, x=x, masked=masked, step=step, abs_step=base_step + step, budget=budget,
            pred=pred, commit=commit, forced=forced, aux=aux, prev_commit_count=prev_commit_count,
            policy_choice=getattr(policy, "last_choice", None) if ran else None,
            extras=getattr(policy, "last_extras", None) if ran else None,
            policy_ran=ran,
            conf=conf,
        )
        if recorder is not None:
            recorder.on_step(view)
        x = torch.where(commit, pred, x)
        commits.append(int(commit.sum().item()))
        prev_commit_count = commit.sum(dim=1)
        done_now = (finished_at < 0) & ~(x == mask_index).any(dim=1)
        finished_at[done_now] = step + 1
        # the previous view is what cross-step features (KL, state-stability deltas) read; when
        # nothing reads them, drop its logp/aux so a second [B, L, V] tensor is not pinned (needs_prev)
        prev_view = view if keep_prev else _light_view(view)
    result = SampleResult(tokens=x, nfe=nfe, commits_per_step=commits, nfe_per_row=finished_at.clamp(min=0))
    if recorder is not None:
        recorder.on_end(x, nfe)
    return result


def resume(forward, policy, state: State, *, mask_index: int, budget: int, device="cpu", **kw) -> SampleResult:
    """Thin wrapper: continue `state` for at most `budget` forward passes."""
    return sample(forward, policy, mask_index=mask_index, budget=budget, device=device, init=state, **kw)


@torch.no_grad()
def sample_continuous(
    forward: Callable[[torch.Tensor, torch.Tensor], Any],
    policy: Policy,
    x_all: torch.Tensor,
    *,
    mask_index: int,
    budget: int,
    batch_size: int,
    device: torch.device | str = "cpu",
    generator: Optional[torch.Generator] = None,
    on_commit: Optional[Callable[[list[int], torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
    seq_within: bool = False,
    gibbs_passes: int = 0,
    gibbs_rep_guard: int = 0,
    gibbs_accept=None,
    gibbs_sweeps: int = 1,
    gibbs_temperature: Optional[float] = None,
    gibbs_top_p: Optional[float] = None,
    gibbs_groups: str = "stride",
    gibbs_group_model: Optional[Any] = None,
    span_rounds: int = 0,
    span_len: int = 16,
    span_count: int = 4,
    span_passes: int = 8,
    span_score_passes: int = 8,
    span_guidance: float = 0.0,
    span_score: str = "pmi",
    guidance: float = 0.0,
    gibbs_guidance: float = 0.0,
    guidance_prompt_len: int = 0,
    stages: int = 1,
    tracer: Optional[Any] = None,
) -> SampleResult:
    """Decode every row of `x_all` [N, L] with at most `budget` forward passes each, keeping the batch full:
    a row that has no masks left leaves the batch at once and the next queued row takes its slot, so the
    number of batch forwards tracks the mean per-row NFE instead of the slowest row of every group of
    `batch_size` (docs/06 §2.1: the static-batch benchmark ran 1,248 forwards for 200 prompts whose mean
    NFE was 54.9, because every batch of 16 waited for its slowest member).

    Rows admitted at different times sit in one batch, so each row carries its own step counter: policies
    and the controller's progress features receive `step` / `budget` as per-row tensors (policy.steps_left_of).
    The previous step's commit mask is kept per slot for the controller's `prev_commit_count` feature; a
    newly admitted row starts from zeros, exactly as the first step of a batched run. Nothing is cached
    across steps in the denoiser, so evicting and admitting a row is a gather / scatter on [N, L].

    Not supported here: recorders and policies that read the previous step's logp / aux (KLASS, the
    cross-step feature group); trace collection stays on `sample`. Per-row results are identical to the
    batched sampler's for any row-independent denoiser and deterministic (greedy or state-keyed sampled)
    decoding; wall-clock is what changes.

    seq_within: the positions a pass selects are committed one at a time in index order, each later one drawn from a
    fresh forward of the state with the earlier ones committed (`_commit_in_order`): the same position sets with exact
    within-pass conditionals, the upper bound of any learned same-pass coupling. Costs one extra forward per extra
    position; `nfe_per_row` counts them.

    gibbs_passes: after decoding, one systematic blocked-Gibbs sweep over the positions that started masked
    (`_gibbs_sweep`): forward r remasks the generated positions whose index in the generated region is r mod
    `gibbs_passes` (so they sit `gibbs_passes` apart) and redraws them by the same sampling rule from the forward of the
    otherwise complete row. Adds `gibbs_passes` forwards per row (fewer if the row generates fewer positions);
    `nfe_per_row` counts them, `passes_per_row` does not.

    gibbs_accept: a factory gen_mask -> accept_fn for _gibbs_sweep (mamba2pd.revise_policy.PolicyHook), or None.
    gibbs_rep_guard: n > 0 gives the sweep the repetition check decoding has (`--rep-defer`): a redraw that would raise
    the number of repeated continuation n-grams among the n windows containing it is rejected and the old token kept
    (`_redraw_keeps_repeats`).

    gibbs_sweeps: with gibbs_passes, run that many sweeps one after another (each position is redrawn once per sweep;
    `gibbs_sweeps` x `gibbs_passes` forwards per row). The stats add up over the sweeps.

    gibbs_temperature: with gibbs_passes, the sampling temperature of the sweep redraws (None = the decoding temperature).
    gibbs_top_p: with gibbs_passes, the top-p of the sweep redraws (None = the decoding top-p); 1.0 with
    gibbs_temperature 1.0 and no min-p redraws from the model's own conditional (top-k still applies).
    gibbs_groups: how a sweep splits the generated positions into its `gibbs_passes` groups (one forward each):
    "stride" (index mod passes: positions `passes` apart, the default), "random" (a fresh random partition into equal
    groups every sweep: the same block size without the spacing), "adaptive" (`_adaptive_groups`: greedy colouring that
    keeps the predicted pairwise interference inside each group low, from the latest entropy of every position and the
    pair model `gibbs_group_model`, an object with `pair_interference(pos, H)` such as policy.InterferenceBudget).
    Top-p / top-k and the state-keyed noise stay as in decoding; the nucleus is taken on the tempered distribution.

    guidance: w > 0 guides every decoding pass by the prompt (`_prompt_guided`, classifier-free guidance with the prompt
    masked as the unconditional input): the pass's log-probs become log_softmax(lp + w (lp - lp_u)), where lp_u is the
    forward of the same state with its first `guidance_prompt_len` positions masked, and position selection and token
    draws both use the guided log-probs. Each guided pass costs two forwards; `nfe_per_row` and the returned forward
    count include the second one, `passes_per_row` does not.

    gibbs_guidance: the same guidance for every forward of the sweeps (two forwards each, counted the same way).

    tracer: optional mamba2pd.step_trace.StepTrace; gets every pass (`on_pass`) and every sweep forward (`on_sweep`) and
    records the rows it traces. Nothing else changes.

    span_rounds: after the draft and the token sweeps, that many span-revision rounds (`_span_revise`): score every
    generated token by how much the prompt supports it (span_score "pmi": log p(x_i | prompt, rest) - log p(x_i | rest
    without the prompt), from `span_score_passes` spaced-group forwards with the prompt and as many with it masked; "lp":
    log p(x_i | prompt, rest) alone, half the forwards), pick the `span_count` non-overlapping windows of `span_len`
    positions (before the row's first end-of-text) with the lowest mean score, remask them and rewrite them in
    `span_passes` passes (dilated order inside each span; prompt guidance `span_guidance` if > 0, two forwards a pass).
    A token-level redraw cannot remove an off-topic or contradictory clause, whose every token fits its neighbours.

    stages: S > 1 decodes the positions that start masked in S contiguous stages of equal length, left to right: a row
    may commit only in its current stage, the policy sees the stage's step / budget (budget / S passes per stage) and
    `count_span` = the stage length (so a power schedule restarts in every stage), the stage's last pass commits what is
    left in it, and a row moves to the next stage once its current one has no masks. Every row needs the same number of
    masked positions, divisible by S, and budget must be divisible by S."""
    if needs_prev(policy):
        raise ValueError("sample_continuous: the policy reads the previous step's logp/aux; use sample()")
    if (float(guidance) or float(gibbs_guidance)) and int(guidance_prompt_len) <= 0:
        raise ValueError("guidance needs guidance_prompt_len > 0 (the prompt positions to mask)")
    if float(guidance) < 0 or float(gibbs_guidance) < 0:
        raise ValueError("guidance weights must be >= 0")
    if float(guidance) and seq_within:
        raise ValueError("guidance is not supported with seq_within")
    x_all = x_all.to(device)
    N, L = x_all.shape
    gen_mask = (x_all == mask_index) if (gibbs_passes > 0 or span_rounds > 0) else None
    span_gen = x_all == mask_index
    if gibbs_groups not in ("stride", "random", "adaptive"):
        raise ValueError("gibbs_groups must be 'stride', 'random' or 'adaptive'")
    if gibbs_groups == "adaptive" and gibbs_group_model is None:
        raise ValueError("gibbs_groups 'adaptive' needs gibbs_group_model")
    ent_all = torch.zeros(x_all.shape, dtype=torch.float32, device=x_all.device) \
        if (gen_mask is not None and gibbs_groups == "adaptive") else None
    S = int(stages)
    if S < 1:
        raise ValueError("stages must be >= 1")
    if S > 1:
        cont0 = x_all == mask_index
        n_cont = cont0.sum(dim=1)
        if not bool((n_cont == n_cont[0]).all()) or int(n_cont[0]) % S or int(budget) % S:
            raise ValueError("stages: every row needs the same number of masked positions, divisible by stages, and the "
                             "budget must be divisible by stages")
        stage_len, stage_budget = int(n_cont[0]) // S, int(budget) // S
        stage_of = torch.where(cont0, torch.div(cont0.long().cumsum(dim=1) - 1, stage_len, rounding_mode="floor"),
                               torch.full_like(cont0, -1, dtype=torch.long))
    finished_at = torch.zeros(N, dtype=torch.long)
    passes_at = torch.zeros(N, dtype=torch.long)
    queue = list(range(N))
    slots: list[int] = []
    step_b = torch.zeros(0, dtype=torch.long, device=device)
    extra_b = torch.zeros(0, dtype=torch.long, device=device)   # seq_within: extra forwards per row
    stage_b = torch.zeros(0, dtype=torch.long, device=device)   # stages: current stage per row
    sstep_b = torch.zeros(0, dtype=torch.long, device=device)   # stages: passes run in the current stage
    prev_commit = torch.zeros(0, L, dtype=torch.bool, device=device)
    forwards = 0
    commits: list[int] = []

    def admit():
        nonlocal step_b, extra_b, stage_b, sstep_b, prev_commit
        n_new = 0
        while len(slots) < batch_size and queue:
            slots.append(queue.pop(0)); n_new += 1
        if n_new:
            step_b = torch.cat([step_b, torch.zeros(n_new, dtype=torch.long, device=device)])
            extra_b = torch.cat([extra_b, torch.zeros(n_new, dtype=torch.long, device=device)])
            stage_b = torch.cat([stage_b, torch.zeros(n_new, dtype=torch.long, device=device)])
            sstep_b = torch.cat([sstep_b, torch.zeros(n_new, dtype=torch.long, device=device)])
            prev_commit = torch.cat([prev_commit, torch.zeros(n_new, L, dtype=torch.bool, device=device)])

    admit()
    while slots:
        idx = torch.tensor(slots, device=device)
        x = x_all.index_select(0, idx)
        masked = x == mask_index
        t = masked.float().mean(dim=1, keepdim=True)
        logp, aux = _unpack_forward(forward(x, t))
        forwards += 1
        if float(guidance):
            logp = _prompt_guided(forward, x, logp, mask_index=mask_index, prompt_len=int(guidance_prompt_len),
                                  w=float(guidance))
            forwards += 1
            extra_b = extra_b + 1
        pred, conf, rank = _propose(logp, x, masked)
        prev_view = _PrevCommit(prev_commit)
        win = block_window(masked)
        elig = masked if win is None else win
        extra_kw = {} if win is None else {"full_masked": masked}
        if S > 1:
            in_stage = stage_of.index_select(0, idx) == stage_b.unsqueeze(1)
            elig = elig & in_stage
            pol_step, budget_b = sstep_b, torch.full_like(step_b, stage_budget)
            extra_kw["count_span"] = stage_len
        else:
            pol_step, budget_b = step_b, torch.full_like(step_b, int(budget))
        last = pol_step >= budget_b - 1
        commit = policy.select(logp, x, elig, pol_step, budget_b, aux=aux, prev=prev_view, generator=generator,
                               conf=conf, pred=pred, rank=rank, **extra_kw) & elig
        stuck = elig.any(dim=1) & ~commit.any(dim=1)
        if bool(stuck.any()):
            ranking = conf.masked_fill(~elig, float("-inf"))
            rows = stuck.nonzero(as_tuple=True)[0]
            cols = ranking[rows].argmax(dim=1)
            commit[rows, cols] = True
        commit = torch.where(last.unsqueeze(1), masked if S == 1 else elig, commit)
        if on_commit is not None:
            on_commit(slots.copy(), step_b, commit, last)
        if tracer is not None:
            tracer.on_pass(slots, step_b, commit, pred, logp, masked)
        if ent_all is not None and bool(commit.any()):          # latest entropy of each position, for adaptive groups
            rr, cc = commit.nonzero(as_tuple=True)
            ent_all[idx[rr], cc] = _entropy_rows(logp[rr, cc])
        if seq_within:
            x, extra, fw = _commit_in_order(forward, x, commit, pred, mask_index)
            forwards += fw
            extra_b = extra_b + extra
        else:
            x = torch.where(commit, pred, x)
        x_all.index_copy_(0, idx, x)
        commits.append(int(commit.sum().item()))
        step_b = step_b + 1
        if S > 1:
            stage_done = ~((x == mask_index) & in_stage).any(dim=1)
            stage_b = stage_b + stage_done.long()
            sstep_b = torch.where(stage_done, torch.zeros_like(sstep_b), sstep_b + 1)
        prev_commit = commit
        done = ~(x == mask_index).any(dim=1)
        if bool(done.any()):
            done_list = done.tolist()
            keep = [i for i, d in enumerate(done_list) if not d]
            for i, d in enumerate(done_list):
                if d:
                    finished_at[slots[i]] = int(step_b[i]) + int(extra_b[i])
                    passes_at[slots[i]] = int(step_b[i])
            slots[:] = [slots[i] for i in keep]
            keep_t = torch.tensor(keep, device=device, dtype=torch.long)
            step_b = step_b.index_select(0, keep_t)
            extra_b = extra_b.index_select(0, keep_t)
            stage_b = stage_b.index_select(0, keep_t)
            sstep_b = sstep_b.index_select(0, keep_t)
            prev_commit = prev_commit.index_select(0, keep_t)
        admit()
    if gen_mask is not None and int(gibbs_passes) > 0:
        if int(gibbs_sweeps) < 1:
            raise ValueError("gibbs_sweeps must be >= 1")
        gstats = {"redraws": 0, "changed": 0, "rejected": 0, "policy_rejected": 0}
        decode_T, decode_p, decode_mp = _SAMPLING["temperature"], _SAMPLING["top_p"], _SAMPLING["min_p"]
        if gibbs_temperature is not None:
            if float(gibbs_temperature) <= 0 or float(decode_T) <= 0:
                raise ValueError("gibbs_temperature needs sampled decoding and a positive value")
            _SAMPLING["temperature"] = float(gibbs_temperature)
        if gibbs_top_p is not None:
            if not 0 < float(gibbs_top_p) <= 1 or float(decode_T) <= 0:
                raise ValueError("gibbs_top_p needs sampled decoding and a value in (0, 1]")
            _SAMPLING["top_p"], _SAMPLING["min_p"] = float(gibbs_top_p), 0.0
        accept_fn = gibbs_accept(gen_mask) if gibbs_accept is not None else None   # RL plan: keep / reject redraws
        try:
            for sweep_i in range(int(gibbs_sweeps)):
                x_all, fw, st = _gibbs_sweep(forward, x_all, gen_mask, mask_index=mask_index, passes=int(gibbs_passes),
                                             batch_size=batch_size, rep_guard=int(gibbs_rep_guard),
                                             guidance=float(gibbs_guidance), prompt_len=int(guidance_prompt_len),
                                             tracer=tracer, sweep_index=sweep_i, groups=gibbs_groups,
                                             group_model=gibbs_group_model, ent=ent_all, accept_fn=accept_fn)
                forwards += fw
                for k in gstats:
                    gstats[k] += st[k]
                per_fw = 2 if float(gibbs_guidance) else 1
                finished_at = finished_at + per_fw * gen_mask.sum(dim=1).clamp(max=int(gibbs_passes)).cpu()
        finally:
            _SAMPLING["temperature"], _SAMPLING["top_p"], _SAMPLING["min_p"] = decode_T, decode_p, decode_mp
        gstats["sweeps"] = int(gibbs_sweeps)
        if gibbs_temperature is not None:
            gstats["temperature"] = float(gibbs_temperature)
        if gibbs_top_p is not None:
            gstats["top_p"] = float(gibbs_top_p)
        gstats["groups"] = gibbs_groups
        if float(gibbs_guidance):
            gstats["guidance"] = float(gibbs_guidance)
    else:
        gstats = None
    if int(span_rounds) > 0:
        sstats = {"span_rounds": int(span_rounds), "span_len": int(span_len), "span_count": int(span_count),
                  "span_passes": int(span_passes), "span_score": span_score, "span_guidance": float(span_guidance),
                  "spans": 0, "changed": 0, "forwards": 0}
        for _ in range(int(span_rounds)):
            x_all, fw_rows, st = _span_revise(forward, x_all, span_gen, mask_index=mask_index, batch_size=batch_size,
                                              span_len=int(span_len), span_count=int(span_count),
                                              passes=int(span_passes), score_passes=int(span_score_passes),
                                              guidance=float(span_guidance), score=span_score,
                                              prompt_len=int(guidance_prompt_len))
            forwards += st["batch_forwards"]
            finished_at = finished_at + fw_rows
            for k_ in ("spans", "changed"):
                sstats[k_] += st[k_]
            sstats["forwards"] += int(fw_rows.max()) if fw_rows.numel() else 0
        gstats = dict(gstats or {}, **sstats)
    return SampleResult(tokens=x_all, nfe=forwards, commits_per_step=commits, nfe_per_row=finished_at,
                        passes_per_row=passes_at, gibbs_stats=gstats)


def _gibbs_sweep(forward, x_all: torch.Tensor, gen_mask: torch.Tensor, *, mask_index: int, passes: int, batch_size: int,
                 rep_guard: int = 0, guidance: float = 0.0, prompt_len: int = 0, tracer=None, sweep_index: int = 0,
                 groups: str = "stride", group_model=None, ent: Optional[torch.Tensor] = None, accept_fn=None):
    """One systematic-scan blocked Gibbs sweep over a decoded [N, L] batch. Forward r (r = 0 .. passes-1) remasks, in each
    row, the positions of `gen_mask` whose index within the row's generated region is r mod `passes`, and redraws them
    with `_propose` (same temperature / top-p / top-k and state-keyed noise as decoding) from the forward of the row
    with everything else in place. Positions outside `gen_mask` (the prompt) never change. Rows are processed in
    static batches of `batch_size`: every row runs the same number of forwards. With `rep_guard` = n > 0, each redraw
    that changes a token goes through `_redraw_keeps_repeats` (in index order, against the row as updated so far) and is
    rejected if it raises the row's repeated continuation n-grams. `groups` replaces "index mod passes" by a random
    partition or the interference-aware one (sample_continuous's gibbs_groups; `ent` [N, L] holds the latest entropies
    and is updated with every redraw). With `guidance` = w > 0 each redraw uses the prompt-guided
    log-probs (`_prompt_guided`, a second forward with the first `prompt_len` positions masked, counted in the forwards).
    `accept_fn` (the RL plan, docs/13 2026-12-03; mamba2pd.revise_policy) is called once per forward with
    (x, pred, cand, logp, sweep_index, r, passes, rows) where cand marks the positions whose proposal differs from the
    current token; it returns a bool [b, L] mask of the proposals to keep, the others keep the current token (before the
    repetition guard, which still applies). None keeps every proposal (the default rule).
    Returns (tokens, batch forwards run, stats) with
    stats = {"redraws": positions redrawn, "changed": redraws whose proposal differs from the current token,
    "rejected": changed redraws the guard rejected, "policy_rejected": changed redraws accept_fn declined}."""
    N, L = x_all.shape
    offset = gen_mask.long().cumsum(dim=1) - 1
    fw = 0
    stats = {"redraws": 0, "changed": 0, "rejected": 0, "policy_rejected": 0}
    for s in range(0, N, batch_size):
        x = x_all[s:s + batch_size]
        g, off = gen_mask[s:s + batch_size], offset[s:s + batch_size]
        gid = _sweep_groups(g, off, passes, groups, sweep_index, s, group_model,
                            None if ent is None else ent[s:s + batch_size])
        if rep_guard:
            rows = x.cpu().tolist()
            gen = g.cpu().tolist()
            counts = [_ngram_counts(row, gr, rep_guard) for row, gr in zip(rows, gen)]
        for r in range(passes):
            sel = g & (gid == r)
            if not bool(sel.any()):
                continue
            xm = x.masked_fill(sel, mask_index)
            logp, _ = _unpack_forward(forward(xm, sel.float().mean(dim=1, keepdim=True)))
            fw += 1
            if guidance:
                logp = _prompt_guided(forward, xm, logp, mask_index=mask_index, prompt_len=int(prompt_len), w=float(guidance))
                fw += 1
            pred, _, _ = _propose(logp, xm, sel)
            stats["redraws"] += int(sel.sum().item())
            stats["changed"] += int((sel & (pred != x)).sum().item())
            if accept_fn is not None:
                cand = sel & (pred != x)
                if bool(cand.any()):
                    keep = accept_fn(x=x, pred=pred, cand=cand, logp=logp, sweep=sweep_index, r=r, passes=passes,
                                     rows=range(s, s + x.shape[0]))
                    stats["policy_rejected"] += int((cand & ~keep).sum().item())
                    pred = torch.where(cand & ~keep, x, pred)
            if ent is not None:
                rr, cc = sel.nonzero(as_tuple=True)
                ent[s + rr, cc] = _entropy_rows(logp[rr, cc])
            old = x.clone() if tracer is not None else None
            if not rep_guard:
                x = torch.where(sel, pred, x)
                if tracer is not None:
                    tracer.on_sweep(sweep_index, r, list(range(s, s + x.shape[0])), sel, pred, old, x, logp)
                continue
            pred_l = pred.cpu().tolist()
            for b, i in sel.nonzero().tolist():
                if pred_l[b][i] != rows[b][i] and not _redraw_keeps_repeats(rows[b], gen[b], counts[b], i,
                                                                              pred_l[b][i], rep_guard):
                    stats["rejected"] += 1
            x = torch.tensor(rows, dtype=x.dtype, device=x.device)
            if tracer is not None:
                tracer.on_sweep(sweep_index, r, list(range(s, s + x.shape[0])), sel, pred, old, x, logp)
        x_all[s:s + batch_size] = x
    return x_all, fw, stats


def _entropy_rows(lp: torch.Tensor) -> torch.Tensor:
    """Entropy (nats) of each row of log-probs lp [n, V] (untempered; -inf entries contribute 0)."""
    out = torch.empty(lp.shape[0], dtype=torch.float32, device=lp.device)
    for s0 in range(0, lp.shape[0], 1024):
        x = lp[s0:s0 + 1024].float()
        p = x.exp()
        out[s0:s0 + 1024] = -torch.where(p > 0, p * x, torch.zeros_like(x)).sum(-1)
    return out


def _sweep_groups(g: torch.Tensor, off: torch.Tensor, passes: int, groups: str, sweep_index: int, row0: int,
                  group_model=None, ent: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Group id in [0, passes) of every generated position of a batch [b, L] (-1 elsewhere) for one sweep."""
    gid = torch.full(g.shape, -1, dtype=torch.long, device=g.device)
    if groups == "stride":
        return torch.where(g, off % passes, gid)
    seed = (int(_SAMPLING["seed"]) * 1000003 + int(sweep_index) * 9176 + int(row0)) % (2 ** 62)
    gen = torch.Generator().manual_seed(seed)
    for b in range(g.shape[0]):
        pos = g[b].nonzero(as_tuple=True)[0]
        n = int(pos.numel())
        if n == 0:
            continue
        if groups == "random":
            perm = torch.randperm(n, generator=gen).to(g.device)
            ids = torch.empty(n, dtype=torch.long, device=g.device)
            ids[perm] = torch.arange(n, device=g.device) % passes
        else:
            ids = _adaptive_groups(pos, ent[b, pos], passes, group_model)
        gid[b, pos] = ids
    return gid


def _adaptive_groups(pos: torch.Tensor, H: torch.Tensor, passes: int, model, window: int = 64) -> torch.Tensor:
    """Interference-aware partition of the positions `pos` [n] (entropies `H` [n]) into `passes` groups of at most
    ceil(n / passes): positions are placed in order of decreasing entropy, each into the group (with room) whose members
    within `window` positions have the smallest summed predicted pair interference D(i, j) + D(j, i) with it
    (model.pair_interference; pairwise additivity, docs/results/order/higher-order-2026-11-24.md). Ties go to the
    smallest group. Uncertain positions therefore end up far from each other inside a group, while confident ones
    may sit closer than a fixed stride would put them."""
    import numpy as np
    n = int(pos.numel())
    cap = -(-n // passes)
    p_np, order = pos.cpu().numpy(), torch.argsort(H.float().cpu(), descending=True).numpy()
    I = model.pair_interference(pos.float().cpu(), H.float().cpu()).numpy()      # [n, n]
    idx_of = {int(p): k for k, p in enumerate(p_np)}
    members = [[] for _ in range(passes)]
    size = np.zeros(passes, dtype=np.int64)
    out = np.zeros(n, dtype=np.int64)
    for k in order:
        cost = np.zeros(passes)
        for gi in range(passes):
            if size[gi] >= cap:
                cost[gi] = np.inf
                continue
            m = members[gi]
            if m:
                mm = np.asarray(m)
                near = mm[np.abs(p_np[mm] - p_np[k]) <= window]
                cost[gi] = I[k, near].sum() if near.size else 0.0
        best = np.flatnonzero(cost == cost.min())
        gi = int(best[np.argmin(size[best])])
        members[gi].append(int(k)); size[gi] += 1; out[k] = gi
    return torch.as_tensor(out, device=pos.device)


@torch.no_grad()
def sample_remdm(forward, x_all: torch.Tensor, *, mask_index: int, steps: int, batch_size: int,
                 device: torch.device | str = "cpu", strategy: str = "loop", eta: float = 0.02, t_on: float = 0.55,
                 t_off: float = 0.05, alpha_on: float = 0.9, generator: Optional[torch.Generator] = None,
                 remask_by: str = "uniform") -> SampleResult:
    """ReMDM (Wang et al. 2025, arXiv 2503.00307, Algorithm 1) on a masked-diffusion model with alpha_t = 1 - t, the
    remasking baseline for open-ended text. `steps` forwards per row on the grid t_k = 1 - k / steps. At step t -> s each
    masked position takes its draw (`_propose`: the configured temperature / top-p / top-k) with probability
    (alpha_s - (1 - sigma) alpha_t) / (1 - alpha_t), and each unmasked generated position is remasked with probability
    sigma (decided on the state before the step). strategy "cap": sigma = min(eta, (1 - alpha_s) / alpha_t) every step
    (the paper's faster-sampling setting, eta 0.04). "loop" (the inference-time-scaling setting, OWT: t_on 0.55,
    t_off 0.05, alpha_on 0.9, eta 0.02): MDLM until t_on with alpha rising linearly to alpha_on, then alpha held at
    alpha_on with ReMDM-cap remasking until t_off, then MDLM to alpha = 1. The last step commits every masked position.
    Static batches; Bernoulli decisions from `generator`.
    remask_by picks WHICH unmasked positions are remasked (their number stays Binomial(n_unmasked, sigma), so the
    compute and the expected remasking rate are ReMDM's): "uniform" (ReMDM), "conf" (ReMDM-conf: sampled with weights
    softmax(-log-prob of the token when it was committed), low-confidence tokens first), "entropy" (the highest-entropy
    positions at commit time, CaRE's high_entropy, arXiv 2607.24763)."""
    if remask_by not in ("uniform", "conf", "entropy"):
        raise ValueError("remask_by must be 'uniform', 'conf' or 'entropy'")
    if strategy not in ("cap", "loop"):
        raise ValueError("strategy must be 'cap' or 'loop'")
    if not 0 < t_off < t_on < 1 or not 0 < alpha_on < 1:
        raise ValueError("ReMDM loop needs 0 < t_off < t_on < 1 and 0 < alpha_on < 1")
    x_all = x_all.to(device)
    N, L = x_all.shape
    K = int(steps)

    def alpha(t: float) -> float:
        if strategy == "cap":
            return 1.0 - t
        if t >= t_on:
            return alpha_on * (1.0 - t) / (1.0 - t_on)
        if t >= t_off:
            return alpha_on
        return alpha_on + (1.0 - alpha_on) * (t_off - t) / t_off

    forwards, remasked = 0, 0
    for b0 in range(0, N, batch_size):
        x = x_all[b0:b0 + batch_size]
        gen = x == mask_index
        conf_rec = torch.zeros(x.shape, dtype=torch.float32, device=x.device)     # log-prob / entropy at commit
        ent_rec = torch.zeros_like(conf_rec)
        for k in range(K):
            t, s_ = 1.0 - k / K, 1.0 - (k + 1) / K
            a_t, a_s = alpha(t), (1.0 if k == K - 1 else alpha(s_))
            in_loop = strategy == "loop" and t_off < t <= t_on
            if strategy == "cap" or in_loop:
                smax = 1.0 if a_t <= 0 else min(1.0, (1.0 - a_s) / a_t)
                if in_loop:
                    smax = min(1.0, (1.0 - a_t) / a_t)       # alpha held: the bound of the constant-alpha step
                sigma = min(float(eta), smax)
            else:
                sigma = 0.0
            masked = x == mask_index
            logp, _ = _unpack_forward(forward(x, masked.float().mean(dim=1, keepdim=True)))
            forwards += 1
            pred, conf, _ = _propose(logp, x, masked)
            p_un = 1.0 if (k == K - 1 or a_t >= 1.0) else max(0.0, min(1.0, (a_s - (1.0 - sigma) * a_t) / (1.0 - a_t)))
            u = torch.rand(x.shape, generator=generator).to(x.device)
            unmask = masked & (u < p_un)
            remask = torch.zeros_like(masked)
            if sigma > 0 and k < K - 1:
                v = torch.rand(x.shape, generator=generator).to(x.device)
                remask = gen & ~masked & (v < sigma)
                if remask_by != "uniform":                       # same count per row, other positions
                    cand = gen & ~masked
                    for bi in range(x.shape[0]):
                        n_r = int(remask[bi].sum())
                        if n_r == 0:
                            continue
                        idx = cand[bi].nonzero(as_tuple=True)[0]
                        if remask_by == "conf":
                            w = torch.softmax(-conf_rec[bi, idx].float(), dim=0).cpu()
                            pick = idx[torch.multinomial(w, n_r, replacement=False, generator=generator).to(idx.device)]
                        else:
                            pick = idx[torch.topk(ent_rec[bi, idx], n_r).indices]
                        remask[bi] = False
                        remask[bi, pick] = True
                remasked += int(remask.sum())
            if bool(unmask.any()):
                rr, cc = unmask.nonzero(as_tuple=True)
                conf_rec[rr, cc] = logp[rr, cc].gather(-1, pred[rr, cc].unsqueeze(-1)).squeeze(-1).float()
                ent_rec[rr, cc] = _entropy_rows(logp[rr, cc])
            x = torch.where(unmask, pred, x)
            x = x.masked_fill(remask, mask_index)
        x_all[b0:b0 + batch_size] = x
    nfe = torch.full((N,), K, dtype=torch.long)
    return SampleResult(tokens=x_all, nfe=forwards, commits_per_step=[], nfe_per_row=nfe, passes_per_row=nfe.clone(),
                        gibbs_stats={"remdm": strategy, "eta": float(eta), "remasked": remasked, "remask_by": remask_by})


def _dilated(n: int) -> list:
    """A dilated (bit-reversal-like) order of range(n): far-apart positions first, neighbours last."""
    order, seen, step = [], set(), 1
    while step < n:
        step *= 2
    while step >= 1:
        for i in range(0, n, step):
            if i not in seen:
                seen.add(i); order.append(i)
        step //= 2
    return order


@torch.no_grad()
def _span_revise(forward, x_all: torch.Tensor, gen_mask: torch.Tensor, *, mask_index: int, batch_size: int,
                 span_len: int, span_count: int, passes: int, score_passes: int, guidance: float, score: str,
                 prompt_len: int):
    """One span-revision round over [N, L] (sample_continuous's span_rounds). Returns (tokens, forwards per row [N],
    stats with batch_forwards / spans / changed)."""
    if score not in ("pmi", "lp"):
        raise ValueError("span_score must be 'pmi' or 'lp'")
    if (score == "pmi" or guidance) and prompt_len <= 0:
        raise ValueError("span revision with pmi scores or guidance needs the prompt length")
    eos = {int(_SAMPLING["eos_id"]), 126081, 126348}           # the configured EOS, and LLaDA's EOS / EOT
    N, L = x_all.shape
    offset = gen_mask.long().cumsum(dim=1) - 1
    fw_rows = torch.zeros(N, dtype=torch.long)
    stats = {"batch_forwards": 0, "spans": 0, "changed": 0}
    for s0 in range(0, N, batch_size):
        x = x_all[s0:s0 + batch_size]
        g, off = gen_mask[s0:s0 + batch_size], offset[s0:s0 + batch_size]
        b = x.shape[0]
        # ---- scores: each generated token predicted with its spaced group masked (about leave-one-out), with and without
        # the prompt
        lp_c = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        lp_u = torch.zeros_like(lp_c)
        for r in range(score_passes):
            sel = g & (off % score_passes == r)
            if not bool(sel.any()):
                continue
            xm = x.masked_fill(sel, mask_index)
            lp, _ = _unpack_forward(forward(xm, sel.float().mean(dim=1, keepdim=True)))
            lp_c = torch.where(sel, lp.gather(-1, x.unsqueeze(-1)).squeeze(-1).float(), lp_c)
            stats["batch_forwards"] += 1
            if score == "pmi":
                xu = xm.clone(); xu[:, :prompt_len] = mask_index
                lpu, _ = _unpack_forward(forward(xu, (xu == mask_index).float().mean(dim=1, keepdim=True)))
                lp_u = torch.where(sel, lpu.gather(-1, x.unsqueeze(-1)).squeeze(-1).float(), lp_u)
                stats["batch_forwards"] += 1
        n_score = score_passes * (2 if score == "pmi" else 1)
        sc = (lp_c - lp_u) if score == "pmi" else lp_c
        sc = torch.where(torch.isfinite(sc), sc, torch.full_like(sc, -50.0)).cpu()
        # ---- choose spans: lowest window means before the first end-of-text, non-overlapping
        span_mask = torch.zeros_like(g)
        orders = []
        for bi in range(b):
            pos = g[bi].nonzero(as_tuple=True)[0].tolist()
            row = x[bi].tolist()
            stop = next((k for k, q in enumerate(pos) if row[q] in eos), len(pos))
            pos = pos[:stop]
            if len(pos) < span_len:
                orders.append([]); continue
            v = sc[bi, pos]
            win = torch.nn.functional.avg_pool1d(v[None, None], span_len, stride=1)[0, 0]      # mean of each window
            chosen, taken = [], torch.zeros(len(pos), dtype=torch.bool)
            for st_ in torch.argsort(win).tolist():
                if len(chosen) >= span_count:
                    break
                if bool(taken[st_:st_ + span_len].any()):
                    continue
                taken[st_:st_ + span_len] = True
                chosen.append(st_)
            dil = _dilated(span_len)
            order = []
            for k in range(span_len):                     # interleave the spans, each in dilated order
                for st_ in sorted(chosen):
                    order.append(pos[st_ + dil[k]])
            for q in order:
                span_mask[bi, q] = True
            orders.append(order)
            stats["spans"] += len(chosen)
        old = x.clone()
        x = x.masked_fill(span_mask, mask_index)
        # ---- rewrite the spans in `passes` passes
        per = 2 if guidance else 1
        done = [0] * b
        run = 0
        for t in range(passes):
            masked = x == mask_index
            if not bool((masked & g).any()):
                break
            run += 1
            lp, _ = _unpack_forward(forward(x, masked.float().mean(dim=1, keepdim=True)))
            if guidance:
                lp = _prompt_guided(forward, x, lp, mask_index=mask_index, prompt_len=prompt_len, w=float(guidance))
            stats["batch_forwards"] += per
            pred, _, _ = _propose(lp, x, masked & g)
            commit = torch.zeros_like(masked)
            for bi in range(b):
                left = len(orders[bi]) - done[bi]
                if left <= 0:
                    continue
                k = left if t == passes - 1 else -(-left // (passes - t))
                for q in orders[bi][done[bi]:done[bi] + k]:
                    commit[bi, q] = True
                done[bi] += k
            x = torch.where(commit, pred, x)
        stats["changed"] += int((span_mask & (x != old)).sum())
        fw_rows[s0:s0 + b] = n_score + per * run              # static batch: every row runs the batch's forwards
        x_all[s0:s0 + batch_size] = x
    return x_all, fw_rows, stats


def _prompt_guided(forward, x: torch.Tensor, logp: torch.Tensor, *, mask_index: int, prompt_len: int, w: float) -> torch.Tensor:
    """Classifier-free guidance by the prompt: forward the state `x` [B, L] again with its first `prompt_len` positions
    masked (the unconditional input: the continuation as it stands, no prompt) and return
    log_softmax(lp + w (lp - lp_u)) over the vocabulary. Entries where either log-prob is not finite (tokens the model
    rules out, or the one-hot rows of committed positions) take no guidance term, so they keep lp."""
    xu = x.clone()
    xu[:, :int(prompt_len)] = mask_index
    lpu, _ = _unpack_forward(forward(xu, (xu == mask_index).float().mean(dim=1, keepdim=True)))
    d = logp.float() - lpu.float()
    d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    g = logp.float() + float(w) * d
    return torch.log_softmax(g, dim=-1).to(logp.dtype)


def _ngram_counts(row: list, gen: list, n: int) -> dict:
    """Counts of the n-grams of `row` whose window lies entirely inside the generated positions (`gen` true)."""
    counts: dict = {}
    for st in range(len(row) - n + 1):
        if all(gen[st:st + n]):
            key = tuple(row[st:st + n])
            counts[key] = counts.get(key, 0) + 1
    return counts


def _redraw_keeps_repeats(row: list, gen: list, counts: dict, i: int, new: int, n: int) -> bool:
    """Set row[i] = new unless that raises the number of the n windows containing i (inside the generated region) whose
    n-gram occurs at least twice among the generated n-grams. `counts` (from `_ngram_counts`) is kept in step with `row`.
    Returns True if the new token was kept, False if the old one was restored."""
    starts = [st for st in range(max(0, i - n + 1), min(i, len(row) - n) + 1) if all(gen[st:st + n])]
    old = row[i]
    old_g = [tuple(row[st:st + n]) for st in starts]
    before = sum(counts.get(k, 0) >= 2 for k in old_g)
    for k in old_g:
        counts[k] -= 1
    row[i] = new
    new_g = [tuple(row[st:st + n]) for st in starts]
    for k in new_g:
        counts[k] = counts.get(k, 0) + 1
    if sum(counts[k] >= 2 for k in new_g) <= before:
        return True
    for k in new_g:
        counts[k] -= 1
    row[i] = old
    for k in old_g:
        counts[k] += 1
    return False


def _commit_in_order(forward, x: torch.Tensor, commit: torch.Tensor, pred: torch.Tensor, mask_index: int):
    """Commit each row's `commit` positions one at a time in index order. The first takes its proposal `pred` (drawn
    from the pass's forward); every later one is drawn again, by the same rule (`_propose`), from a fresh forward of
    the row with the earlier ones committed. Returns (x, extra forwards per row [B], batch forwards run)."""
    k = commit.long().cumsum(dim=1) - 1
    x = torch.where(commit & (k == 0), pred, x)
    extra = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    n_max = int(commit.sum(dim=1).max().item()) if bool(commit.any()) else 0
    fw = 0
    for m in range(1, n_max):
        sel = commit & (k == m)
        rows = sel.any(dim=1).nonzero(as_tuple=True)[0]
        xa, sel_a = x.index_select(0, rows), sel.index_select(0, rows)
        masked_a = xa == mask_index
        logp_a, _ = _unpack_forward(forward(xa, masked_a.float().mean(dim=1, keepdim=True)))
        fw += 1
        pred_a, _, _ = _propose(logp_a, xa, sel_a)
        x = x.index_copy(0, rows, torch.where(sel_a, pred_a, xa))
        extra[rows] += 1
    return x, extra, fw


class _PrevCommit:
    """The slice of a previous StepView the controller's features read (`commit`), per slot."""
    __slots__ = ("commit", "logp", "aux")

    def __init__(self, commit: torch.Tensor):
        self.commit, self.logp, self.aux = commit, None, None
