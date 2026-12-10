"""Trace recording and the on-disk trace format (the contract shared with controller.py,
diagnostics.py and dagger.py).

One `.pt` file per kept (row, step): `<run_dir>/<member>/p{prompt_id:06d}_s{abs_step:04d}.pt` (a
recovery tail adds `_t{tail_id:06d}` and names itself after its ORIGIN prompt, see `trace_path`) with
    x       int32 [L]     pre-commit tokens (mask_index where masked)
    pos     int32 [n]     masked positions of that state
    feats   float16 [n,D] controller features at those positions (features.build_features)
    pred    int32 [n]     argmax proposals at pos
    label   int8 [n]      1/0 future-stability label, -1 unknown (excluded from every loss and metric)
    commit  bool [n]      the rollout policy committed it at this step (including forced commits)
    extras  bool [n]      locks above the schedule floor (FloorPlusExtras), else all False
    forced  bool [n]      committed by the sampler's progress guarantee or last-step dump
    prob    float16 [n]   the controller's lock probability if a controller ran, else NaN
    meta    dict          prompt_id, member, policy, step, abs_step, budget, f, prev_commit_count,
                          policy_choice (-1/0/1), label_source, expert_p, feature_spec, model, seed,
                          is_tail, keep_reasons, policy_ran (+ origin_* for tails, + caller extras)
and `<run_dir>/manifest.json` per run (write_manifest / load_manifest).

Which states are kept (docs/01 §3.5 level 0, "S ≈ 4 stratified snapshots"): a seeded hash of
(prompt_id, abs_step) below `keep_ratio` (a uniform subsample of the trajectory, the TraceLock
default), the first and last pre-commit state of a row, the first state whose committed fraction
crosses each threshold in `snapshot_f`, and the state right after the row's largest commit set so far
(the state most contaminated by a big one-shot commit). Only masked positions are stored and features
are float16, so a 1024-token state costs about n_masked x D x 2 bytes.

Labels: `own_final` is filled at on_end from the trajectory's own final tokens and is only valid when
the trace policy is the expert (E_p traces and recovery tails); `expert_e8` leaves -1 until the caller
relabels the pending states with mamba2pd.expert and calls `finalize`; `none` stays -1.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from types import SimpleNamespace
from typing import Callable, Optional, Sequence

import torch

from mamba2pd.common import write_json
from mamba2pd.features import FeatureSpec, Projection, build_features
from mamba2pd.policy import FixedRate
from mamba2pd.sampler import StepView, sample

LABEL_SOURCES = ("own_final", "expert_e8", "none")
RecordKey = tuple[int, int]   # (prompt_id, abs_step) within a member


def _hash01(seed: int, prompt_id: int, abs_step: int) -> float:
    """Deterministic uniform in [0, 1) for the keep-by-ratio rule (stable across runs and batchings)."""
    h = hashlib.blake2b(f"{seed}|{prompt_id}|{abs_step}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0 ** 64


def trace_path(out_dir: str, member: str, prompt_id: int, abs_step: int, tail_id: Optional[int] = None) -> str:
    """`<run_dir>/<member>/p{prompt_id:06d}_s{abs_step:04d}.pt`, with `_t{tail_id:06d}` appended for a
    recovery tail.

    `prompt_id` in the NAME is always the id of the source document: for a tail that is the prompt its
    origin state came from, not the tail's own id. train_controller.split_by_prompt hashes exactly this
    number, so a tail and the prompt it continues land on the same side of the train/validation split;
    a tail whose file said `p{tail_id}` used to hash into a namespace unrelated to (and colliding with)
    the real prompt ids, which put continuations of a validation document into the training set. The
    `_t` counter keeps the names unique: several snapshots of one prompt each have their own tail, and
    each tail restarts its own step numbering at 0."""
    stem = f"p{int(prompt_id):06d}_s{int(abs_step):04d}"
    if tail_id is not None:
        stem += f"_t{int(tail_id):06d}"
    return os.path.join(out_dir, member, stem + ".pt")


def policy_ran(view: StepView) -> bool:
    """Did the sampler consult the policy at this step?

    It does not at the last step of the budget: `sampler.sample` force-commits every remaining position
    there without calling `policy.select` (the hard-budget dump, docs/01 §3.5 component E). A policy's
    `last_probs` / `last_extras` / `last_choice` therefore still hold the PREVIOUS step's values at that
    step, and storing them next to this step's positions would attribute decisions to the controller that
    it never made on this state — exactly the states the reference trajectory never visits. Records of the
    dump carry `prob = NaN`, `extras = False` and `policy_choice = -1` instead, so
    diagnostics.false_lock_rates drops them from `fl_rule` / `accept_rate` (it keys on `isfinite(prob)`)
    while still counting their commits, labels and features, which are all genuinely this step's.

    The sampler states this at the source (`StepView.policy_ran`, which is also why `policy_choice` and
    `extras` are None there); the step comparison stays as the fallback for a hand-built view."""
    ran = getattr(view, "policy_ran", None)
    if ran is not None:
        return bool(ran)
    return int(view.step) < int(view.budget) - 1


def controller_feature_fn(ctrl) -> Callable[[StepView], Optional[torch.Tensor]]:
    """`feature_fn` for TraceRecorder that reuses the features a ControllerPolicy built this step.

    Without it a controller rollout builds the feature tensor twice per kept step -- once inside
    `ControllerPolicy.probs` and once inside the recorder -- and the recorder's copy starts by
    duplicating the [B, L, V] log-probabilities. `ControllerPolicy.take_feats` returns the tensor only
    when the step's own (logp, masked, step, budget) match, so the dump step (where the policy never
    ran) and every non-controller recorder fall through to the recorder's own build."""
    def fn(view: StepView) -> Optional[torch.Tensor]:
        take = getattr(ctrl, "take_feats", None)
        if take is None or view.logp is None:
            return None
        return take(view.logp, view.masked, view.step, view.budget)
    return fn


class TraceRecorder:
    """Sampler recorder that turns kept pre-commit states into contract-format files.

    One recorder serves one member directory across many `sample` calls: call `bind_rows(keys)` before
    each call with one key per batch row (prompt ids; for a tail recorder the origin keys, which get
    fresh tail ids). `feature_fn(view) -> [B, L, D]` overrides the feature computation (e.g. to reuse
    the features a ControllerPolicy already built this step); otherwise features come from
    `build_features(spec, proj)` for the kept rows only. `prob_getter()` returns the controller's last
    lock probabilities [B, L] (or None) so `prob` can be stored.

    `skip_first` (default: on for tail recorders) drops step 0 of every trajectory. A recovery tail is
    E_p resumed FROM the state being relabelled, so its step 0 IS that state: recording it again stores
    a byte-identical (x, pos, label) twice, under a second member and a second prompt id, with
    `steps_left_frac` / `required_rate` / `prev_commit_log` from a fresh E_p call instead of the
    deployment loop's -- a clean counterexample that teaches the controller those three schedule
    features (the §3.5 component-D fix) are label-irrelevant, exactly at the on-policy states. The
    origin record already carries the state with its true schedule context."""

    def __init__(self, out_dir: str, member: str, *, mask_index: int, spec: FeatureSpec,
                 prompt_ids: Optional[Sequence[int]] = None, feature_fn: Optional[Callable[[StepView], torch.Tensor]] = None,
                 proj: Optional[Projection] = None, keep_ratio: float = 0.3, always_keep_first_last: bool = True,
                 snapshot_f: Sequence[float] = (0.1, 0.3, 0.5, 0.75), snapshot_after_max_batch: bool = True,
                 label_source: str = "own_final", expert_p: int = 8, policy_name: str = "", model_name: str = "",
                 seed: int = 0, is_tail: bool = False, meta_extra: Optional[dict] = None,
                 prob_getter: Optional[Callable[[], Optional[torch.Tensor]]] = None, tail_id_start: int = 0,
                 skip_first: Optional[bool] = None):
        if label_source not in LABEL_SOURCES:
            raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got {label_source!r}")
        self.out_dir, self.member = out_dir, member
        self.mask_index, self.spec, self.proj = int(mask_index), spec, proj
        self.feature_fn, self.prob_getter = feature_fn, prob_getter
        self.keep_ratio = float(keep_ratio)
        self.always_keep_first_last = bool(always_keep_first_last)
        self.snapshot_f = tuple(sorted(float(f) for f in snapshot_f))
        self.snapshot_after_max_batch = bool(snapshot_after_max_batch)
        self.label_source, self.expert_p = label_source, int(expert_p)
        self.policy_name, self.model_name, self.seed, self.is_tail = policy_name, model_name, int(seed), bool(is_tail)
        self.meta_extra = dict(meta_extra or {})
        self.skip_first = bool(is_tail) if skip_first is None else bool(skip_first)
        self.needs_prev = bool(spec.cross_step)   # sampler.needs_prev: only cross-step features read prev.logp
        self._next_tail_id = int(tail_id_start)
        # per-call row state
        self._prompt_ids: list[int] = []
        self._name_ids: list[int] = []
        self._origins: Optional[list] = None
        self._last_f: list[float] = []
        self._max_prev: list[int] = []
        self._prev_view: Optional[StepView] = None
        self._stash: dict[RecordKey, tuple[int, dict]] = {}
        # across calls
        self._pending: dict[RecordKey, dict] = {}
        self.paths: list[str] = []
        self.n_files = self.n_positions = self.n_positives = self.n_labelled = 0
        self.n_trajectories = self.n_steps_seen = self.nfe_total = 0
        if prompt_ids:
            self.bind_rows(list(prompt_ids))

    # ---- row binding ------------------------------------------------------------------------------
    def bind_rows(self, keys: Sequence) -> None:
        """Name the rows of the next `sample` call. Ordinary recorder: `keys` are the prompt ids. Tail
        recorder: `keys` are the origin keys ((prompt_id, abs_step) of the relabelled state); each row
        gets a fresh, unique tail id as its prompt_id so continuations of different snapshots of the
        same prompt never collide on disk, and the origin is kept in meta."""
        if self._stash:
            raise RuntimeError("bind_rows() called while a trajectory is still open (on_end not seen)")
        if self.is_tail:
            self._origins = list(keys)
            self._prompt_ids = [self._next_tail_id + i for i in range(len(keys))]
            self._next_tail_id += len(keys)
            # the file name carries the ORIGIN prompt id (see trace_path): the split must group a tail
            # with the document it continues. The tail id stays the record's own prompt_id, so the
            # keep-by-ratio hash and the on-disk keys remain unique per continuation.
            self._name_ids = [self._origin_pid(k, i) for i, k in enumerate(keys)]
        else:
            self._origins = None
            self._prompt_ids = [int(k) for k in keys]
            self._name_ids = list(self._prompt_ids)
        B = len(self._prompt_ids)
        self._last_f = [-1.0] * B
        self._max_prev = [0] * B
        self._prev_view = None

    @staticmethod
    def _origin_pid(key, fallback: int) -> int:
        """The source document's prompt id behind a tail key ((prompt_id, abs_step) from
        `TraceRecorder.pending`); `fallback` (the row index) when the caller passed something else."""
        if isinstance(key, (tuple, list)) and len(key) == 2:
            try:
                return int(key[0])
            except (TypeError, ValueError):
                return int(fallback)
        try:
            return int(key)
        except (TypeError, ValueError):
            return int(fallback)

    # ---- recorder protocol --------------------------------------------------------------------------
    def on_step(self, view: StepView) -> None:
        B = view.batch_size
        if len(self._prompt_ids) != B:
            raise RuntimeError(f"recorder bound to {len(self._prompt_ids)} rows but the batch has {B}; call bind_rows() first")
        self.n_steps_seen += 1
        if self.skip_first and view.step == 0:
            # the origin record already holds this state, with the schedule context it was visited in
            self._prev_view = view if self.needs_prev else None
            return
        masked = view.masked
        f = view.committed_fraction().tolist()
        prev_cnt = view.prev_commit_count.tolist() if view.prev_commit_count is not None else [0] * B
        kept: list[int] = []
        reasons: list[list[str]] = []
        for b in range(B):
            if not bool(masked[b].any()):
                continue   # row already finished: no pre-commit state to record
            r: list[str] = []
            if self.keep_ratio > 0 and _hash01(self.seed, self._prompt_ids[b], view.abs_step) < self.keep_ratio:
                r.append("ratio")
            if self.always_keep_first_last:
                if view.step == 0:
                    r.append("first")
                if view.step == view.budget - 1 or not bool((masked[b] & ~view.commit[b]).any()):
                    r.append("last")
            if any(self._last_f[b] < thr <= f[b] for thr in self.snapshot_f):
                r.append("snapshot_f")
            if self.snapshot_after_max_batch and prev_cnt[b] > self._max_prev[b]:
                r.append("max_batch")
            self._last_f[b] = float(f[b])
            self._max_prev[b] = max(self._max_prev[b], int(prev_cnt[b]))
            if r:
                kept.append(b)
                reasons.append(r)
        if kept:
            rows = torch.tensor(kept, dtype=torch.long, device=view.x.device)
            feats = self._features(view, rows, all_rows=len(kept) == B)
            prob = self.prob_getter() if (self.prob_getter is not None and policy_ran(view)) else None
            for j, b in enumerate(kept):
                self._stash_record(view, b, feats[j], prob, f[b], int(prev_cnt[b]), reasons[j])
        # only the cross-step feature group reads the previous step's logp / aux; keeping the view
        # otherwise pins a second [B, L, V] tensor (3.3 GB on the real model) for the whole next step
        self._prev_view = view if self.needs_prev else None

    def on_end(self, tokens: torch.Tensor, nfe: int) -> None:
        self.n_trajectories += len(self._prompt_ids)
        self.nfe_total += int(nfe)
        toks = tokens.detach().cpu()
        for key, (b, rec) in self._stash.items():
            if self.label_source == "own_final":
                final = toks[b][rec["pos"].long()]
                rec["label"] = (rec["pred"].long() == final).to(torch.int8)
                self.write(rec)
            elif self.label_source == "none":
                self.write(rec)
            else:
                self._pending[key] = rec
        self._stash = {}
        self._prev_view = None

    # ---- internals ----------------------------------------------------------------------------------
    def _features(self, view: StepView, rows: torch.Tensor, all_rows: bool) -> torch.Tensor:
        """[len(rows), L, D] float32 features for the kept rows.

        `feature_fn(view)` (set by the CLIs to `ControllerPolicy.take_feats`, see
        `controller_feature_fn`) returns the [B, L, D] tensor the policy already built for this very
        step, so a controller rollout pays one feature build per step instead of two; it may return
        None (the dump step, a tail, any non-controller run) and then the features are built here.

        Either way the [B, L, V] log-probabilities are never duplicated: when every row is kept the
        tensors go in as they are, and otherwise only the kept rows are gathered. The old code always
        ran `view.logp[rows]`, which at `rows = arange(B)` -- the `first` keep rule at step 0 -- copied
        the whole 3.3 GB tensor and then ran the vocabulary-sized entropy temporaries over the copy."""
        if self.feature_fn is not None:
            feats = self.feature_fn(view)
            if feats is not None:
                return (feats if all_rows else feats[rows]).float()
        def take(t):
            return t if (all_rows or t is None or not torch.is_tensor(t)) else t[rows]
        aux = {k: take(v) for k, v in view.aux.items()} if view.aux is not None else None
        prev = None
        if self.spec.cross_step and self._prev_view is not None:
            pv = self._prev_view
            prev = SimpleNamespace(logp=take(pv.logp), commit=take(pv.commit),
                                   aux={k: take(v) for k, v in pv.aux.items()} if pv.aux is not None else None)
        pcc = take(view.prev_commit_count) if view.prev_commit_count is not None else None
        return build_features(take(view.logp), take(view.x), take(view.masked), view.step, view.budget,
                              aux, prev, self.spec, self.proj, prev_commit_count=pcc)

    def _stash_record(self, view: StepView, b: int, feats_row: torch.Tensor, prob: Optional[torch.Tensor],
                      f: float, prev_cnt: int, reasons: list[str]) -> None:
        pos = view.masked[b].nonzero(as_tuple=True)[0]
        n = int(pos.numel())
        pid = self._prompt_ids[b]
        name_id = self._name_ids[b] if self._name_ids else pid
        ran = policy_ran(view)
        if prob is not None:
            prob_n = prob[b, pos].detach().to(torch.float16).cpu()
        else:
            prob_n = torch.full((n,), float("nan"), dtype=torch.float16)
        if ran and view.extras is not None:
            extras = view.extras[b, pos]
        else:
            extras = torch.zeros(n, dtype=torch.bool, device=pos.device)
        choice = int(view.policy_choice[b].item()) if (ran and view.policy_choice is not None) else -1
        meta = {
            "prompt_id": int(pid), "member": self.member, "policy": self.policy_name,
            "step": int(view.step), "abs_step": int(view.abs_step), "budget": int(view.budget),
            "f": float(f), "prev_commit_count": int(prev_cnt), "policy_choice": choice,
            "label_source": self.label_source, "expert_p": self.expert_p,
            "feature_spec": self.spec.to_dict(), "model": self.model_name, "seed": self.seed,
            "is_tail": self.is_tail, "keep_reasons": list(reasons), "n_masked": n, "policy_ran": ran,
        }
        if self.is_tail:
            meta["tail_id"] = int(pid)
            meta["name_prompt_id"] = int(name_id)
        if self._origins is not None:
            origin = self._origins[b]
            if isinstance(origin, (tuple, list)) and len(origin) == 2:
                meta["origin_prompt_id"], meta["origin_abs_step"] = int(origin[0]), int(origin[1])
            else:
                meta["origin_key"] = str(origin)
        meta.update(self.meta_extra)
        rec = {
            "x": view.x[b].detach().to(torch.int32).cpu(),
            "pos": pos.to(torch.int32).cpu(),
            "feats": feats_row[pos].detach().to(torch.float16).cpu(),
            "pred": view.pred[b, pos].detach().to(torch.int32).cpu(),
            "label": torch.full((n,), -1, dtype=torch.int8),
            # distributional labels (expert relabelling only, see expert._StabilityTracker): 1 - TV between this
            # state's sampling distribution and the expert's at commit time, and their collision probability
            "label_tv": torch.full((n,), float("nan"), dtype=torch.float16),
            "label_coll": torch.full((n,), float("nan"), dtype=torch.float16),
            "commit": view.commit[b, pos].detach().bool().cpu(),
            "extras": extras.detach().bool().cpu(),
            "forced": view.forced[b, pos].detach().bool().cpu(),
            "prob": prob_n,
            "meta": meta,
        }
        self._stash[(int(pid), int(view.abs_step))] = (b, rec)

    # ---- relabelling ----------------------------------------------------------------------------------
    def pending(self) -> list[tuple[RecordKey, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """States awaiting expert labels: (key, x_precommit [L] long, pred [L] long, masked [L] bool).
        `pred` is the full-length proposal vector (equal to x at committed positions, as under SUBS)."""
        out = []
        for key, rec in self._pending.items():
            x = rec["x"].long()
            pos = rec["pos"].long()
            pred = x.clone()
            pred[pos] = rec["pred"].long()
            masked = torch.zeros_like(x, dtype=torch.bool)
            masked[pos] = True
            out.append((key, x, pred, masked))
        return out

    def finalize(self, labels_by_key: dict[RecordKey, torch.Tensor], stability_by_key: Optional[dict] = None,
                 extra_meta: Optional[dict] = None) -> int:
        """Write the pending records whose key has labels (int8 [L] full-length, gathered at pos), with the
        distributional labels when `stability_by_key` has (tv [L], coll [L], band [L]) for the key: label_tv = 1 - tv,
        label_coll = coll, expert_band = the positions the expert committed at its first step. Returns the number written; keys without labels stay pending."""
        n = 0
        for key in list(self._pending):
            if key not in labels_by_key:
                continue
            rec = self._pending.pop(key)
            pos = rec["pos"].long()
            lab = labels_by_key[key].detach().cpu()
            rec["label"] = lab[pos].to(torch.int8)
            if extra_meta:
                rec["meta"].update(extra_meta)
            if stability_by_key is not None and key in stability_by_key:
                tv, coll, band = stability_by_key[key]
                rec["label_tv"] = (1.0 - tv.detach().cpu()[pos]).clamp(0.0, 1.0).to(torch.float16)
                rec["label_coll"] = coll.detach().cpu()[pos].clamp(0.0, 1.0).to(torch.float16)
                rec["expert_band"] = band.detach().cpu()[pos].bool()
            self.write(rec)
            n += 1
        return n

    def write(self, rec: dict) -> str:
        meta = rec["meta"]
        if meta.get("is_tail"):
            path = trace_path(self.out_dir, self.member, meta.get("name_prompt_id", meta["prompt_id"]),
                              meta["abs_step"], tail_id=meta.get("tail_id", meta["prompt_id"]))
        else:
            path = trace_path(self.out_dir, self.member, meta["prompt_id"], meta["abs_step"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(rec, path)
        lab = rec["label"]
        self.n_files += 1
        self.n_positions += int(lab.numel())
        self.n_labelled += int((lab >= 0).sum().item())
        self.n_positives += int((lab == 1).sum().item())
        self.paths.append(path)
        return path

    def stats(self) -> dict:
        return {"files": self.n_files, "positions": self.n_positions, "positives": self.n_positives,
                "labelled": self.n_labelled, "trajectories": self.n_trajectories, "steps_seen": self.n_steps_seen,
                "nfe": self.nfe_total, "pending": len(self._pending), "label_source": self.label_source,
                "is_tail": self.is_tail, "policy": self.policy_name}


# ---- projection --------------------------------------------------------------------------------------

class _HiddenSampler:
    """Recorder collecting last-block outputs at chosen steps and random positions."""

    def __init__(self, steps: set[int], per_state: int, generator: torch.Generator):
        self.steps, self.per_state, self.g = steps, per_state, generator
        self.samples: list[torch.Tensor] = []

    def on_step(self, view: StepView) -> None:
        if view.step not in self.steps:
            return
        if view.aux is None or "h" not in view.aux:
            raise ValueError("fit_projection needs aux['h'] from the forward (attach hooks, see mamba2pd.hooks)")
        h = view.aux["h"][:, :, -1].float().reshape(-1, view.aux["h"].shape[-1])   # last block output
        n = min(self.per_state, h.shape[0])
        idx = torch.randperm(h.shape[0], generator=self.g)[:n].to(h.device)
        self.samples.append(h[idx].cpu())

    def on_end(self, tokens, nfe) -> None:
        pass


@torch.no_grad()
def fit_projection(forward_aux, *, mask_index: int, length: int, d_model: int, k: int, n_rows: int = 8,
                   device="cpu", p: int = 8, n_states: int = 4, seed: int = 0, per_state: int = 4096) -> Projection:
    """Fit the PCA projection d_model -> k on last-block outputs sampled from an E_p run over `n_rows`
    all-mask rows: `n_states` steps chosen at random (seeded) over the trajectory, `per_state` random
    (row, position) pairs at each. The run stops at the last chosen step (E_p is deterministic, so this
    is a prefix of the full trajectory). The caller saves it next to the run (save_projection) so every
    later collection and the controller reuse the same map."""
    g = torch.Generator().manual_seed(int(seed))
    budget = max(1, -(-length // p))
    n_states = max(1, min(int(n_states), budget))
    chosen = set(torch.randperm(budget, generator=g)[:n_states].tolist())
    rec = _HiddenSampler(chosen, int(per_state), g)
    sample(forward_aux, FixedRate(p), batch_size=int(n_rows), length=int(length), mask_index=mask_index,
           budget=max(chosen) + 1, device=device, recorder=rec)
    h = torch.cat(rec.samples, dim=0)
    proj = Projection(d_model, k).fit(h)
    return proj.to(device)


def projection_sha(proj: Projection) -> str:
    """sha256 of the projection weights (mean and weight), to identify a projection across runs."""
    h = hashlib.sha256()
    for name in ("weight", "mean"):
        h.update(getattr(proj, name).detach().cpu().contiguous().float().numpy().tobytes())
    return h.hexdigest()


def save_projection(proj: Projection, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in proj.state_dict().items()}, "d_model": proj.d_model, "k": proj.k}, path)
    return projection_sha(proj)


def load_projection(path: str, device="cpu") -> Projection:
    d = torch.load(path, map_location="cpu", weights_only=True)
    proj = Projection(int(d["d_model"]), int(d["k"]))
    proj.load_state_dict(d["state_dict"])
    return proj.to(device)


# ---- manifest, discovery, loading -------------------------------------------------------------------

def write_manifest(run_dir: str, manifest: dict) -> str:
    path = os.path.join(run_dir, "manifest.json")
    write_json(path, manifest)
    return path


def load_manifest(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "manifest.json")) as f:
        return json.load(f)


def load_trace(path: str) -> dict:
    """One trace record with every tensor on CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def _member_files(member_dir: str) -> list[str]:
    """Trace files of one member: `p{prompt}_s{step}.pt` and the tails' `p{origin}_s{step}_t{tail}.pt`."""
    return sorted(glob.glob(os.path.join(member_dir, "p*_s*.pt")))


def _member_label_source(member_dir: str, first_file: str) -> str:
    """The label source of a member directory: from the run manifest when there is one (no file is
    opened), else from the first record (every record of a member shares its label source)."""
    run_dir = os.path.dirname(os.path.abspath(member_dir))
    name = os.path.basename(os.path.abspath(member_dir))
    mpath = os.path.join(run_dir, "manifest.json")
    if os.path.isfile(mpath):
        try:
            info = load_manifest(run_dir).get("members", {}).get(name)
        except (OSError, json.JSONDecodeError):
            info = None
        if info and "label_source" in info:
            return str(info["label_source"])
    return str(load_trace(first_file)["meta"]["label_source"])


def iter_trace_files(paths: Sequence[str], label_sources: Optional[Sequence[str]] = None,
                     members: Optional[Sequence[str]] = None) -> list[str]:
    """Trace files under run directories, member directories or explicit files, optionally filtered
    by member name (directory name) and label source. Explicit files are filtered by reading their meta."""
    want_src = set(label_sources) if label_sources is not None else None
    want_mem = set(members) if members is not None else None
    files: list[str] = []
    for p in paths:
        if os.path.isfile(p):
            if want_mem is not None and os.path.basename(os.path.dirname(os.path.abspath(p))) not in want_mem:
                continue
            if want_src is not None and load_trace(p)["meta"]["label_source"] not in want_src:
                continue
            files.append(p)
            continue
        if not os.path.isdir(p):
            raise FileNotFoundError(p)
        member_dirs = [p] if _member_files(p) else sorted(d for d in glob.glob(os.path.join(p, "*")) if os.path.isdir(d))
        for d in member_dirs:
            name = os.path.basename(os.path.abspath(d))
            if want_mem is not None and name not in want_mem:
                continue
            fs = _member_files(d)
            if not fs:
                continue
            if want_src is not None and _member_label_source(d, fs[0]) not in want_src:
                continue
            files.extend(fs)
    return files


def summarize_run(run_dir: str) -> dict:
    """Counts per member from the files on disk (opens every file): files, positions, labelled,
    positives, label sources, tail flag; plus run totals."""
    members: dict = {}
    for d in sorted(glob.glob(os.path.join(run_dir, "*"))):
        if not os.path.isdir(d):
            continue
        fs = _member_files(d)
        if not fs:
            continue
        m = {"files": 0, "positions": 0, "labelled": 0, "positives": 0, "label_sources": set(), "is_tail": False, "prompts": set()}
        for path in fs:
            rec = load_trace(path)
            lab = rec["label"]
            m["files"] += 1
            m["positions"] += int(lab.numel())
            m["labelled"] += int((lab >= 0).sum().item())
            m["positives"] += int((lab == 1).sum().item())
            m["label_sources"].add(rec["meta"]["label_source"])
            m["is_tail"] = bool(rec["meta"].get("is_tail", False))
            m["prompts"].add(int(rec["meta"]["prompt_id"]))
        m["label_sources"] = sorted(m["label_sources"])
        m["prompts"] = len(m["prompts"])
        members[os.path.basename(d)] = m
    return {
        "run_dir": run_dir,
        "members": members,
        "total_files": sum(m["files"] for m in members.values()),
        "total_positions": sum(m["positions"] for m in members.values()),
        "total_labelled": sum(m["labelled"] for m in members.values()),
        "total_positives": sum(m["positives"] for m in members.values()),
    }
