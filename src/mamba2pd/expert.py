"""The labelling expert E_p and the queries built on it (docs/01 §3.5).

    E_p(s) := from state s, repeatedly commit the min(p, |M|) most confident masked positions with
              their argmax until no mask remains            (policy.FixedRate(p), p = 8 everywhere)

E_p is deterministic and Markov in the pre-commit state x, so the future-stability label
y(s, i) = 1[argmax p_i(s) = E_p(s)_i] is a *function of the state* and can be computed at any state,
on or off the reference trajectory, by one continuation of ceil(|M|/p) forward passes. That is what
makes DAgger-style relabelling possible without a verifiable reward, and what forbids the alternative:
labelling a state by the final output of the trajectory that *visited* it (own-final labels) certifies
every hard lock as correct, because a committed token never changes afterwards (§3.5, "the
self-confirmation trap"). Own-final labels are valid only when the trace policy is the expert itself.

This module provides
- `expert_final`: batched, mask-count-bucketed continuations of many states (the expert query);
- `expert_labels` / `relabel`: the labels those continuations induce;
- `check_determinism` (D0): does E_p resumed from a stored state in a different batch composition
  reproduce the reference final? (bf16 scan kernels and argmax ties could break it);
- `divergence_and_bad_commit` (D1): how far a non-expert trajectory drifted from the expert's own;
- `rowwise_forward`: forwards rows one at a time, for models whose output depends on the batch row
  index (the CPU fake denoiser keys its target on the row; the real denoiser does not need it).
"""
from __future__ import annotations

import random
from typing import Any, Callable, Optional, Sequence

import torch

from mamba2pd.policy import FixedRate, expert_budget
from mamba2pd.sampler import State, StepView, sample

Forward = Callable[[torch.Tensor, torch.Tensor], Any]

# committed-fraction buckets used by check_determinism's per-bucket report
_F_BUCKETS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))


def rowwise_forward(forward: Forward) -> Forward:
    """Return a forward that runs `forward` on each batch row separately and re-stacks the outputs.

    The expert re-batches states freely (bucketing by mask count, DAgger relabelling, D0), which is only
    sound when the denoiser's output for a row is a function of that row's tokens alone. The real model
    satisfies this; tests/fakemodel.py's FakeDenoiser does not: its target and logit noise are indexed
    by the batch row, so the same x in row 3 and in row 0 are different "documents". Forwarding rows one
    at a time pins every row to document 0 and restores the Markov property; every fake-mode CLI path
    goes through this wrapper. On the real model it is merely slower (no batching), so it is never used
    there."""
    def fn(x: torch.Tensor, t: torch.Tensor):
        outs = [forward(x[i : i + 1], t[i : i + 1]) for i in range(x.shape[0])]
        if isinstance(outs[0], tuple):
            logp = torch.cat([o[0] for o in outs], dim=0)
            aux = {k: (torch.cat([o[1][k] for o in outs], dim=0) if torch.is_tensor(outs[0][1][k]) else outs[0][1][k])
                   for k in outs[0][1]}
            return logp, aux
        return torch.cat(outs, dim=0)
    return fn


class _StabilityTracker:
    """Recorder for one expert continuation batch: at the first step (the snapshot states themselves) it keeps the
    sampling distribution q0 of every masked position (`sampler.sampling_probs`, fp16, dense over the vocabulary);
    whenever the expert commits a position it compares q0 with the distribution q the expert drew that position
    from, giving per position
        tv   = TV(q0, q) = 1/2 sum_v |q0(v) - q(v)|      (1 - tv: the probability that locking the current draw
                                                          agrees with the expert's draw under the best coupling,
                                                          the speculative-sampling acceptance rate)
        coll = sum_v q0(v) q(v)                          (the probability they agree when drawn independently:
                                                          the expected value of the token-equality label; 1 on
                                                          the expert's first step, whose draws reuse the state's
                                                          noise and so reproduce the recorded tokens)
    1 - TV is the best-coupling agreement (speculative sampling's acceptance rate); with this sampler's independent
    later draws the realised disagreement is 1 - coll >= TV, so TV-based gate numbers are a distributional
    discrepancy, not the token false-lock rate.
    Everything else is forwarded to `inner` (the recovery-tail recorder, if any)."""

    def __init__(self, inner=None):
        self.inner = inner
        self.q0: Optional[torch.Tensor] = None
        self.rowmap: Optional[torch.Tensor] = None
        self.tv: Optional[torch.Tensor] = None
        self.coll: Optional[torch.Tensor] = None
        self.band: Optional[torch.Tensor] = None     # [B, L] bool: positions the expert commits at its FIRST step

    def on_step(self, view) -> None:
        from mamba2pd.sampler import sampling_probs
        if self.q0 is None:
            m = view.masked
            r, c = m.nonzero(as_tuple=True)
            self.rowmap = torch.full(m.shape, -1, dtype=torch.long, device=m.device)
            self.rowmap[r, c] = torch.arange(r.numel(), device=m.device)
            self.q0 = torch.empty(r.numel(), view.logp.shape[-1], dtype=torch.float16, device=m.device)
            for s0 in range(0, r.numel(), 1024):
                self.q0[s0 : s0 + 1024] = sampling_probs(view.logp[r[s0 : s0 + 1024], c[s0 : s0 + 1024]], torch.float16)
            self.tv = torch.full(m.shape, float("nan"), device=m.device)
            self.coll = torch.full(m.shape, float("nan"), device=m.device)
            first = True
        else:
            first = False
        com = view.commit & (self.rowmap >= 0)
        if bool(com.any()):
            r, c = com.nonzero(as_tuple=True)
            for s0 in range(0, r.numel(), 1024):
                rr, cc = r[s0 : s0 + 1024], c[s0 : s0 + 1024]
                q = sampling_probs(view.logp[rr, cc])
                q0 = self.q0[self.rowmap[rr, cc]].float()
                self.tv[rr, cc] = 0.5 * (q - q0).abs().sum(dim=-1)
                self.coll[rr, cc] = (q * q0).sum(dim=-1)
            if first:
                # the expert's first step: its draws use the same state-keyed noise as the recorded proposals, so
                # they ARE the recorded tokens (agreement 1, not the independent-draw collision) -- and these
                # positions are the "expert band" a floor ranked like the expert commits anyway (see the record's
                # expert_band and controller.TraceDataset)
                self.coll[r, c] = 1.0
                self.band = com.clone()
        if self.inner is not None:
            self.inner.on_step(view)

    def on_end(self, tokens, nfe) -> None:
        self.q0 = None                                    # free the [n, V] buffer before the next group
        if self.inner is not None:
            self.inner.on_end(tokens, nfe)


def _run_groups(forward: Forward, states: Sequence[torch.Tensor], groups: Sequence[Sequence[int]], *,
                p: int, mask_index: int, device, tail_recorder=None, tail_keys: Optional[Sequence] = None,
                stats: Optional[dict] = None, stability_out: Optional[list] = None) -> list[torch.Tensor]:
    """Continue every state with E_p, one `sample` call per group of state indices. Groups are
    batches: rows of a group are forwarded together until the *longest* row finishes, so rows that
    finish earlier cost idle forwards (their masks are gone, the sampler skips nothing per row). The
    caller chooses the groups to keep that waste small. `stats`, if given, accumulates the forward
    counts: 'nfe' (batched forward calls), 'row_forwards' (calls x rows), 'idle_row_forwards' (row
    forwards spent on already finished rows), 'n_batches'.

    The budget is exactly `expert_budget(masked, p)`, so the sampler's hard-budget dump fires on the
    last step of every continuation. That is expected, not a defect: at that step every row has at most
    p masks left, so committing all of them is precisely FixedRate(p)'s own action (see its docstring).
    The consequence is bookkeeping only -- the final record of an expert member or a recovery tail
    carries `forced = True` and `policy_ran = False`, which is why `false_lock_rates` shows a nonzero
    `fl_forced` and a `forced_frac` of roughly p / |M_0| even on a pure expert member."""
    finals: list[Optional[torch.Tensor]] = [None] * len(states)
    policy = FixedRate(p)
    for g in groups:
        if not g:
            continue
        x = torch.stack([states[i] for i in g]).to(device)
        masked = x == mask_index
        budget = expert_budget(masked, p)
        tracker = _StabilityTracker(tail_recorder) if stability_out is not None else None
        if budget == 0:
            toks, nfe = x, 0
        else:
            if tail_recorder is not None and hasattr(tail_recorder, "bind_rows"):
                keys = [tail_keys[i] for i in g] if tail_keys is not None else list(g)
                tail_recorder.bind_rows(keys)
            res = sample(forward, policy, mask_index=mask_index, budget=budget, device=device,
                         init=State(x=x, step=0, budget=budget), recorder=tracker if tracker is not None else tail_recorder)
            toks, nfe = res.tokens, res.nfe
        if stability_out is not None:
            for j, i in enumerate(g):
                if tracker is not None and tracker.tv is not None:
                    band = tracker.band[j].detach().cpu() if tracker.band is not None else torch.zeros(x.shape[1], dtype=torch.bool)
                    stability_out[i] = (tracker.tv[j].detach().cpu(), tracker.coll[j].detach().cpu(), band)
                else:
                    nan = torch.full((x.shape[1],), float("nan"))
                    stability_out[i] = (nan, nan.clone(), torch.zeros(x.shape[1], dtype=torch.bool))
        if stats is not None:
            need = torch.ceil(masked.sum(dim=1).float() / p).long()
            stats["nfe"] = stats.get("nfe", 0) + nfe
            stats["row_forwards"] = stats.get("row_forwards", 0) + nfe * len(g)
            stats["idle_row_forwards"] = stats.get("idle_row_forwards", 0) + int((nfe - need).clamp(min=0).sum().item())
            stats["n_batches"] = stats.get("n_batches", 0) + 1
        for j, i in enumerate(g):
            finals[i] = toks[j].detach().cpu()
    return finals  # type: ignore[return-value]


def bucket_groups(states: Sequence[torch.Tensor], mask_index: int, batch_size: int) -> list[list[int]]:
    """Group state indices into batches of similar mask count (descending), so each batch's rows need
    nearly the same number of expert steps. With S states of varied fill this keeps the idle-forward
    overhead of `_run_groups` at a few percent instead of the ~50% that arbitrary batching would cost."""
    n_masks = [int((s == mask_index).sum().item()) for s in states]
    order = sorted(range(len(states)), key=lambda i: (-n_masks[i], i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


@torch.no_grad()
def expert_final(forward: Forward, states: Sequence[torch.Tensor], *, p: int = 8, mask_index: int,
                 batch_size: int = 16, device="cpu", tail_recorder=None, tail_keys: Optional[Sequence] = None,
                 stats: Optional[dict] = None, stability_out: Optional[list] = None) -> list[torch.Tensor]:
    """E_p(s) for every pre-commit state s in `states` (each [L] long), returned in the input order as
    CPU [L] long tensors with no mask left.

    States are bucketed by mask count and run in batches of `batch_size`; a batch runs until its
    most-masked row is done, so the other rows of the batch are forwarded idle for the difference
    (bounded by the mask-count spread inside a bucket; `stats['idle_row_forwards']` reports it).

    `tail_recorder` (a mamba2pd.trace.TraceRecorder or any sampler Recorder) receives every
    continuation as an E_p trace: the "recovery tail" of docs/01 §3.5 level 0, i.e. a contaminated
    context decoded carefully. Own-final labels are valid on those traces because the trace policy is
    the expert. Before each batch the recorder's `bind_rows` is called with the states' `tail_keys`
    (default: their indices) so it can name the rows and record their origin.

    `stability_out`, if given (a list), is filled with one (tv [L], coll [L], band [L]) triple of CPU tensors per state,
    NaN at positions that were not masked: the distributional stability of each masked position between the state
    and the moment the expert commits it, and the expert's first-step commit set (`_StabilityTracker`)."""
    if len(states) == 0:
        return []
    groups = bucket_groups(states, mask_index, max(1, int(batch_size)))
    if stability_out is not None:
        stability_out[:] = [None] * len(states)
    return _run_groups(forward, states, groups, p=p, mask_index=mask_index, device=device,
                       tail_recorder=tail_recorder, tail_keys=tail_keys, stats=stats, stability_out=stability_out)


def relabel_pending_records(rec, forward, *, expert_p: int, mask_index: int, device, batch_size: int, stats: dict,
                            tail_recorder=None, stability: bool = True, rollouts: int = 1) -> int:
    """E_{expert_p}-relabel every pending state of a TraceRecorder (batched, bucketed by mask count), with the
    token-equality label and -- when `stability` -- the distributional ones (1 - TV and the collision probability,
    see `_StabilityTracker`); the continuations go to `tail_recorder` as recovery tails when given. Writes the
    records and returns how many.

    `rollouts` > 1 runs the reference sampler that many times from every state with independent noise (the
    global sampling seed is offset per rollout and restored), and stores the MEAN of the distributional labels
    over the rollouts (a rollout's own first-step band, where TV is 0 by construction, is left out of its mean);
    the token label and `expert_band` come from the first rollout (the recording seed, i.e. the deployed floor's
    order). One rollout's label_tv has a test-retest Spearman of only 0.30 on this model (docs/03), so averaging K
    of them raises the reliability to about K*0.30 / (1 + (K - 1)*0.30): 0.46 at K = 2, 0.56 at K = 3."""
    pend = rec.pending()
    if not pend:
        return 0
    keys = [k for k, _, _, _ in pend]
    states = [x for _, x, _, _ in pend]
    K = max(1, int(rollouts)) if stability else 1   # without stability labels only the first rollout is used
    from mamba2pd.sampler import configure_sampling, sampling_config
    base_cfg = sampling_config()
    stabs: list[Optional[list]] = []
    finals = None
    try:
        for k in range(K):
            if k > 0:
                cfg = dict(base_cfg)
                cfg["seed"] = int(base_cfg["seed"]) + 1000 * k
                configure_sampling(**cfg)
            stab: Optional[list] = [] if stability else None
            fin = expert_final(forward, states, p=expert_p, mask_index=mask_index, batch_size=batch_size, device=device,
                               tail_recorder=tail_recorder if k == 0 else None,
                               tail_keys=keys if (tail_recorder is not None and k == 0) else None,
                               stats=stats, stability_out=stab)
            if k == 0:
                finals = fin
            stabs.append(stab)
    finally:
        if K > 1:
            configure_sampling(**base_cfg)
    labels, extra = {}, {}
    for j, ((key, _, pred, masked), x_star) in enumerate(zip(pend, finals)):
        labels[key] = expert_labels(x_star.unsqueeze(0), pred.unsqueeze(0), masked.unsqueeze(0))[0]
        if stability and all(st is not None and st[j] is not None for st in stabs):
            if K == 1:
                extra[key] = stabs[0][j]
            else:
                tv0, coll0, band0 = stabs[0][j]
                tvs, colls = [], []
                for st in stabs:
                    tv, coll, band = st[j]
                    nan = torch.full_like(tv, float("nan"))
                    tvs.append(torch.where(band, nan, tv))
                    colls.append(torch.where(band, nan, coll))
                tv_m = torch.nanmean(torch.stack(tvs), dim=0)
                coll_m = torch.nanmean(torch.stack(colls), dim=0)
                # a position inside every rollout's first-step band keeps the first rollout's value (TV 0 there)
                tv_m = torch.where(torch.isnan(tv_m), tv0, tv_m)
                coll_m = torch.where(torch.isnan(coll_m), coll0, coll_m)
                extra[key] = (tv_m, coll_m, band0)
    return rec.finalize(labels, extra if stability else None, extra_meta={"label_rollouts": K})


def expert_labels(x_star: torch.Tensor, pred: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """Future-stability labels: int8 [B, L] with 1/0 = (pred == x_star) at masked positions and -1
    elsewhere (committed positions carry no label: the lock is untestable after the fact)."""
    x_star = x_star.to(pred.device)
    agree = (pred == x_star).to(torch.int8)
    return torch.where(masked, agree, torch.full_like(agree, -1))


@torch.no_grad()
def relabel(forward: Forward, records: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], *,
            p: int = 8, mask_index: int, batch_size: int = 16, device="cpu", tail_recorder=None,
            tail_keys: Optional[Sequence] = None, stats: Optional[dict] = None) -> list[torch.Tensor]:
    """Labels for a list of (x_precommit [L], pred [L], masked [L]) records in one batched expert pass:
    one int8 [L] label vector per record (1/0 at masked positions, -1 elsewhere)."""
    finals = expert_final(forward, [r[0] for r in records], p=p, mask_index=mask_index, batch_size=batch_size,
                          device=device, tail_recorder=tail_recorder, tail_keys=tail_keys, stats=stats)
    out = []
    for (_, pred, masked), x_star in zip(records, finals):
        pred_c, masked_c = pred.detach().cpu(), masked.detach().cpu().bool()
        out.append(expert_labels(x_star.unsqueeze(0), pred_c.unsqueeze(0), masked_c.unsqueeze(0))[0])
    return out


class _StateKeeper:
    """Recorder that keeps every pre-commit state of every row that still has masks."""

    def __init__(self):
        self.rows: list[int] = []
        self.steps: list[int] = []
        self.fs: list[float] = []
        self.xs: list[torch.Tensor] = []

    def on_step(self, view: StepView) -> None:
        f = view.committed_fraction().tolist()
        for b in range(view.batch_size):
            if bool(view.masked[b].any()):
                self.rows.append(b)
                self.steps.append(view.abs_step)
                self.fs.append(float(f[b]))
                self.xs.append(view.x[b].detach().clone().cpu())

    def on_end(self, tokens, nfe) -> None:
        self.tokens, self.nfe = tokens.detach().cpu(), nfe


def _bucket_name(f: float) -> str:
    for lo, hi in _F_BUCKETS:
        if lo <= f < hi:
            return f"f[{lo:.2f},{min(hi, 1.0):.2f})"
    return "f[?]"


@torch.no_grad()
def check_determinism(forward: Forward, *, mask_index: int, length: int, n_rows: int = 8, p: int = 8,
                      device="cpu", init_states: Optional[Sequence[torch.Tensor]] = None,
                      compare_batch_sizes: Sequence[int] = (1, 4), max_states: Optional[int] = None,
                      seed: int = 0) -> dict:
    """D0 (docs/01 §3.5): run E_p from all-mask rows (or from `init_states`), keep every pre-commit
    state, resume each kept state in a *different* batch composition (a seeded shuffle chunked into
    batches of each size in `compare_batch_sizes`) and compare the resumed final with the reference
    final of that row. On a deterministic, batch-independent model every position agrees; bf16 scan
    kernels or argmax ties broken differently across batch shapes show up as disagreement, in which
    case labels must be computed in fp32 (the plan's fallback).

    Returns {'p', 'n_rows', 'length', 'n_states', 'reference_nfe', 'by_batch_size': {bs: {'agreement',
    'n_states_disagree', 'n_disagree_positions', 'per_bucket': {bucket: agreement}, 'nfe'}},
    'agreement' (min over batch sizes), 'ok' (agreement >= 0.995)}. `max_states` subsamples the kept
    states (seeded) to bound the cost on the real model (L=1024, p=8: 128 x n_rows states otherwise)."""
    if init_states is not None:
        x0 = torch.stack([s.to(torch.long) for s in init_states]).to(device)
    else:
        x0 = torch.full((n_rows, length), mask_index, dtype=torch.long, device=device)
    keeper = _StateKeeper()
    budget = expert_budget(x0 == mask_index, p)
    ref = sample(forward, FixedRate(p), mask_index=mask_index, budget=max(budget, 1), device=device,
                 init=State(x=x0, step=0, budget=budget), recorder=keeper)
    ref_tokens = ref.tokens.detach().cpu()
    idx = list(range(len(keeper.xs)))
    if max_states is not None and len(idx) > max_states:
        idx = sorted(random.Random(seed).sample(idx, max_states))
    states = [keeper.xs[i] for i in idx]
    rows = [keeper.rows[i] for i in idx]
    fs = [keeper.fs[i] for i in idx]
    L = x0.shape[1]
    out: dict = {"p": p, "n_rows": int(x0.shape[0]), "length": int(L), "n_states": len(states),
                 "reference_nfe": ref.nfe, "by_batch_size": {}}
    worst = 1.0
    for bs in compare_batch_sizes:
        order = list(range(len(states)))
        random.Random(seed + 1000 * int(bs)).shuffle(order)
        groups = [order[i : i + int(bs)] for i in range(0, len(order), int(bs))]
        stats: dict = {}
        finals = _run_groups(forward, states, groups, p=p, mask_index=mask_index, device=device, stats=stats)
        per_bucket_hits: dict[str, list[float]] = {}
        n_bad_pos = 0
        n_bad_states = 0
        agreements = []
        for i, fin in enumerate(finals):
            same = fin == ref_tokens[rows[i]]
            a = float(same.float().mean().item())
            agreements.append(a)
            n_bad_pos += int((~same).sum().item())
            n_bad_states += int(a < 1.0)
            per_bucket_hits.setdefault(_bucket_name(fs[i]), []).append(a)
        agreement = float(sum(agreements) / len(agreements)) if agreements else 1.0
        worst = min(worst, agreement)
        out["by_batch_size"][int(bs)] = {
            "agreement": agreement,
            "n_states_disagree": n_bad_states,
            "n_disagree_positions": n_bad_pos,
            "per_bucket": {k: float(sum(v) / len(v)) for k, v in sorted(per_bucket_hits.items())},
            "nfe": stats.get("nfe", 0),
        }
    out["agreement"] = worst
    out["ok"] = bool(worst >= 0.995)
    return out


def divergence_and_bad_commit(x_precommit: torch.Tensor, masked: torch.Tensor, x_star_state: torch.Tensor,
                              x_star_origin: torch.Tensor, prefix_len: int = 0) -> dict:
    """D1 (docs/01 §3.5): for a state s_t visited by some policy pi, with E_p(s_t) = `x_star_state` and
    E_p(s_0) = `x_star_origin`:
    - div = fraction of the masked positions of s_t where E_p(s_t) != E_p(s_0), i.e. how much the
      relevant target has moved away from the origin-anchored one (component B);
    - bad_commit = fraction of pi's committed positions whose token is not what E_p(s_0) produced,
      i.e. commits the expert would never have made (the mismatch gap without a controller).
    The first `prefix_len` positions (a prompt, committed from the start) are excluded from both."""
    masked = masked.bool().cpu()
    x = x_precommit.cpu()
    xs, xo = x_star_state.cpu(), x_star_origin.cpu()
    scope = torch.ones_like(masked)
    scope[:prefix_len] = False
    m = masked & scope
    c = (~masked) & scope
    n_m, n_c = int(m.sum()), int(c.sum())
    n_div = int((m & (xs != xo)).sum())
    n_bad = int((c & (x != xo)).sum())
    return {
        "div": n_div / n_m if n_m else 0.0,
        "bad_commit": n_bad / n_c if n_c else 0.0,
        "n_masked": n_m, "n_committed": n_c, "n_div": n_div, "n_bad": n_bad,
        "f": 1.0 - float(masked.float().mean().item()),
    }
