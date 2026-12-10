"""Round-0 trace collection (docs/01 §3.5 level 0 (i)): a family of controller-free samplers covering
the deployment regime, every non-expert state relabelled by E_8 resumed from it, and each relabel
continuation stored as an E_8 "recovery tail" with free labels.

    python -m mamba2pd.collect --out RUN_DIR [--prompts prompts.jsonl --prefix-len 256] --n-prompts 1000
    python -m mamba2pd.collect --fake --fake-length 32 --n-prompts 8 --out /tmp/x --proj random --proj-dim 4 --relabel-batch 4

Member spec (`--members`): comma-separated `<name>[@budget]:<share>` with names
    e<p>       FixedRate(p); budget defaults to ceil(L/p). Own-final labels ONLY when p == --expert-p and
               the budget is large enough that the sampler's last-step dump never fires (then the trace
               policy IS the expert); every other member is relabelled with E_8.
    uni        UniformSchedule (the fixed L/K benchmark baseline); needs @budget
    thr<tau>   ConfidenceThreshold(tau) (Fast-dLLM; under a small budget it produces the forced-dump states)
    rr         RandomRate(1, min(128, L)) (covers the commits-per-step axis)
    noisy      Noisy(FixedRate(expert_p), eps=0.1, k_extra=2) (DART-style forced low-confidence commits)
    klass      KLASS(0.9, 0.05)
Prompts are partitioned across members by share (a seeded permutation, each prompt under one member).
Non-expert members record with the snapshot rule only (keep_ratio 0 unless --keep-ratio-others), then
their pending states are relabelled with expert_final in mask-count buckets of --relabel-batch, and the
continuations are recorded as member `<name>_tail` (E_8 traces, own-final labels, --keep-ratio) unless
--no-tails.

Reproducibility: the stochastic members (`rr@*`, `noisy`) draw shape-[B] and shape-[B, L] randoms from
one generator per member, so the stream a given prompt consumes depends on where it sits in its batch.
A re-run at a different --batch-size is therefore a different dataset even at the same --seed (and the
ragged final batch shifts the stream for everything after it). Pin --batch-size together with --seed
when a collection has to be reproduced; the deterministic members (e8, e32@*, thr*) are unaffected.

Fake mode: the CPU FakeDenoiser keys its target on the batch row, so the forward is wrapped row-wise
(mamba2pd.expert.rowwise_forward) to make it a function of x alone; since every unconditional start
would then be the same document, each fake prompt gets a distinct two-token prefix derived from its id.
Stdout carries exactly one JSON summary line; progress goes to stderr.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Optional

import torch

from mamba2pd.common import (add_label_dtype_arg, add_model_args, add_sampling_args, apply_sampling_args, build_model, initial_state, label_forward,
                             load_prompts, log)
from mamba2pd.expert import expert_final, expert_labels, relabel_pending_records, rowwise_forward
from mamba2pd.features import FeatureSpec, Projection
from mamba2pd.policy import (KLASS, ConfidenceThreshold, FixedRate, FloorPlusExtras, Noisy, Policy, RandomRate,
                             UniformSchedule)
from mamba2pd.sampler import sample, sampling_config
from mamba2pd.trace import TraceRecorder, fit_projection, load_projection, save_projection, write_manifest

DEFAULT_MEMBERS = "e8:0.5,e32@32:0.15,thr0.9@32:0.15,rr@32:0.1,noisy:0.1"
_NAME_RE = re.compile(r"^(e|x|uni|thr|fx|rr|noisy|klass)(\d+(?:\.\d+)?)?$")


@dataclass
class MemberSpec:
    """One sampler family of the round-0 collection."""
    name: str            # as written in the spec, e.g. "thr0.9@32" (also the member directory name)
    kind: str            # e | uni | thr | rr | noisy | klass
    param: Optional[float]
    budget: int
    share: float
    label_source: str    # own_final (E_expert_p under a sufficient budget) or expert_e8

    def make_policy(self, length: int, expert_p: int, generator: torch.Generator) -> Policy:
        if self.kind in ("e", "x"):     # x: the same sampler, but its states are relabelled by E_p (label_tv)
            return FixedRate(int(self.param))
        if self.kind == "fx":           # the deployment rule with training-free extras: floor + threshold
            return FloorPlusExtras(ConfidenceThreshold(float(self.param)), cap=None, generator=generator, floor=True)
        if self.kind == "uni":
            return UniformSchedule()
        if self.kind == "thr":
            return ConfidenceThreshold(float(self.param))
        if self.kind == "rr":
            return RandomRate(1, min(128, length), generator=generator)
        if self.kind == "noisy":
            return Noisy(FixedRate(expert_p), eps=0.1, k_extra=2, generator=generator)
        if self.kind == "klass":
            return KLASS(0.9, 0.05)
        raise ValueError(self.kind)


def parse_members(spec: str, length: int, expert_p: int, prefix_len: int = 0) -> list[MemberSpec]:
    """Parse the member grammar; the default budget is the expert's ceil(L/expert_p) (uni needs an
    explicit budget because its schedule is defined by it)."""
    default_budget = math.ceil(length / expert_p)
    # x<p> / fx<tau> stand for the DEPLOYED sampler: their default budget is the deployment one, ceil((L - prefix) / p)
    # (96 at L 1024, prefix 256), not ceil(L / p) = 128, or the controller's budget features (steps-left fraction,
    # required rate) at their states would never match deployment
    deploy_budget = lambda p_: math.ceil(max(length - int(prefix_len), 1) / p_)
    out: list[MemberSpec] = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if ":" not in tok:
            raise ValueError(f"member {tok!r}: expected '<name>[@budget]:<share>'")
        head, share_s = tok.rsplit(":", 1)
        share = float(share_s)
        if share < 0:
            raise ValueError(f"member {tok!r}: negative share")
        budget: Optional[int] = None
        if "@" in head:
            head, b = head.split("@", 1)
            budget = int(b)
            if budget < 1:
                raise ValueError(f"member {tok!r}: budget must be >= 1")
        m = _NAME_RE.match(head)
        if not m:
            raise ValueError(f"member {tok!r}: unknown name {head!r} (e<p>, x<p>, uni, thr<tau>, fx<tau>, rr, noisy, klass)")
        kind, arg = m.group(1), m.group(2)
        if kind in ("e", "x"):
            if arg is None or "." in arg:
                raise ValueError(f"member {tok!r}: {kind} needs an integer rate, e.g. {kind}8")
            param: Optional[float] = float(int(arg))
            if budget is None:
                budget = deploy_budget(int(arg)) if kind == "x" else math.ceil(length / int(arg))
        elif kind in ("thr", "fx"):
            if arg is None:
                raise ValueError(f"member {tok!r}: {kind} needs a threshold, e.g. {kind}0.9")
            param = float(arg)
            if kind == "fx" and budget is None:
                budget = deploy_budget(expert_p)
            if not 0.0 < param < 1.0:
                raise ValueError(f"member {tok!r}: threshold must be in (0, 1)")
        else:
            if arg is not None:
                raise ValueError(f"member {tok!r}: {kind} takes no parameter")
            param = None
            if kind == "uni" and budget is None:
                raise ValueError(f"member {tok!r}: uni needs an explicit budget, e.g. uni@32")
        if budget is None:
            budget = default_budget
        is_expert = kind == "e" and int(param) == expert_p and budget >= math.ceil(length / expert_p)
        out.append(MemberSpec(name=tok.rsplit(":", 1)[0], kind=kind, param=param, budget=budget, share=share,
                              label_source="own_final" if is_expert else "expert_e8"))
    if not out:
        raise ValueError("empty member spec")
    names = [m.name for m in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate member names in {spec!r}")
    if sum(m.share for m in out) <= 0:
        raise ValueError("member shares sum to zero")
    return out


def partition_prompts(n: int, members: list[MemberSpec], seed: int) -> dict[str, list[int]]:
    """Assign prompt ids 0..n-1 to members by share (largest-remainder rounding, every member with a
    positive share gets at least one prompt when n allows) after a seeded permutation, so file order
    in the prompt set does not correlate with the member."""
    total = sum(m.share for m in members)
    raw = [n * m.share / total for m in members]
    counts = [int(math.floor(r)) for r in raw]
    for i, m in enumerate(members):
        if m.share > 0 and counts[i] == 0 and sum(counts) < n:
            counts[i] = 1
    rest = n - sum(counts)
    order = sorted(range(len(members)), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    i = 0
    while rest > 0:
        counts[order[i % len(order)]] += 1
        rest -= 1
        i += 1
    while sum(counts) > n:   # the >=1 rule can overshoot on tiny n
        j = max(range(len(members)), key=lambda k: counts[k])
        counts[j] -= 1
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed))).tolist()
    out: dict[str, list[int]] = {}
    at = 0
    for m, c in zip(members, counts):
        out[m.name] = sorted(perm[at : at + c])
        at += c
    return out


class CountingForward:
    """Counts forward calls and row-forwards (calls x batch rows) through the denoiser."""

    def __init__(self, fn):
        self.fn, self.calls, self.rows = fn, 0, 0

    def __call__(self, x, t):
        self.calls += 1
        self.rows += int(x.shape[0])
        return self.fn(x, t)


def fake_prompts(n: int, vocab: int) -> list[list[int]]:
    """Distinct two-token prefixes for fake mode (see the module docstring)."""
    return [[pid % vocab, (pid // vocab) % vocab] for pid in range(n)]


_STABILITY = [True]
_ROLLOUTS = [1]   # set from --stability-labels


def _relabel_pending(rec: TraceRecorder, tail_rec: Optional[TraceRecorder], forward, *, expert_p: int,
                     mask_index: int, device, batch_size: int, stats: dict) -> int:
    """E_8-relabel every pending state of `rec` in bucketed batches, recording the continuations
    as recovery tails when `tail_rec` is given; returns the number of records written."""
    return relabel_pending_records(rec, forward, expert_p=expert_p, mask_index=mask_index, device=device,
                                   batch_size=batch_size, stats=stats, tail_recorder=tail_rec, stability=_STABILITY[0], rollouts=_ROLLOUTS[0])


def run_collection(args) -> dict:
    _STABILITY[0] = bool(getattr(args, "stability_labels", True))
    _ROLLOUTS[0] = max(1, int(getattr(args, "label_rollouts", 1)))
    t0 = time.time()
    handle = build_model(args, want_aux=not args.no_hidden or not args.no_mamba or args.cross_step)
    L = handle.length
    expert_p = int(args.expert_p)
    members = parse_members(args.members, L, expert_p, prefix_len=int(args.prefix_len) if args.prompts else 0)
    snapshot_f = tuple(float(s) for s in args.snapshot_f.split(",") if s.strip())
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    # ---- features and the forward -----------------------------------------------------------------
    aux_ok = handle.forward_aux is not None
    hidden = (not args.no_hidden) and aux_ok
    mamba = (not args.no_mamba) and aux_ok
    cross = bool(args.cross_step) and aux_ok
    notes: list[str] = []
    if not aux_ok and (not args.no_hidden or not args.no_mamba or args.cross_step):
        notes.append("hidden-state hooks unavailable on this model: confidence-only features")
    spec = FeatureSpec(proj_dim=int(args.proj_dim) if hidden else 0, hidden=hidden, local=True, glob=True,
                       mamba=mamba, cross_step=cross)
    need_aux = hidden or mamba or cross
    base_forward = handle.forward_aux if need_aux else handle.forward_plain
    if handle.fake is not None:
        base_forward = rowwise_forward(base_forward)
        notes.append("fake mode: row-wise forward and per-prompt two-token prefixes")
    forward = CountingForward(base_forward)
    # the relabel continuations may need a different precision from the roll-outs (docs/01 section 3.5 D0)
    expert_forward = CountingForward(label_forward(base_forward, args.label_dtype, handle, notes)) \
        if args.label_dtype == "fp32" and handle.fake is None else forward
    log(f"model {handle.name} L={L} d={handle.d_model} features={spec.dim()} ({spec.to_dict()})")

    # ---- projection -------------------------------------------------------------------------------
    proj: Optional[Projection] = None
    proj_info: dict = {"mode": args.proj, "path": None, "sha": None, "source": None}
    if hidden:
        proj_path = os.path.join(out_dir, "projection.pt")
        if args.proj == "fit":
            n_rows = max(1, min(int(args.proj_rows), int(args.batch_size)))
            proj = fit_projection(forward, mask_index=handle.mask_index, length=L, d_model=handle.d_model,
                                  k=int(args.proj_dim), n_rows=n_rows, device=handle.device, p=expert_p, seed=args.seed)
        elif args.proj == "random":
            proj = Projection(handle.d_model, int(args.proj_dim)).random_init(args.seed).to(handle.device)
        else:
            proj = load_projection(args.proj, handle.device)
            if proj.d_model != handle.d_model or proj.k != int(args.proj_dim):
                raise ValueError(f"projection {args.proj} is {proj.d_model}->{proj.k}, model needs {handle.d_model}->{args.proj_dim}")
            proj_info["source"] = os.path.abspath(args.proj)
        # the run directory always carries its own copy, so later runs and the controller can point at it
        proj_info["sha"] = save_projection(proj, proj_path)
        proj_info["path"] = os.path.abspath(proj_path)
        log(f"projection {args.proj}: {handle.d_model}->{proj.k} sha={proj_info['sha'][:12]} ({forward.calls} forwards)")
    proj_forwards = forward.calls

    # ---- prompts ----------------------------------------------------------------------------------
    n = int(args.n_prompts)
    prompts = load_prompts(args.prompts, handle, int(args.prefix_len), n)
    if prompts is not None:
        if not prompts:
            raise ValueError(f"no prompt in {args.prompts} has >= {args.prefix_len} tokens")
        if int(args.prefix_len) >= L:
            raise ValueError(f"--prefix-len {args.prefix_len} must be < length {L}")
        if len(prompts) < n:
            log(f"only {len(prompts)} prompts of >= {args.prefix_len} tokens; using {len(prompts)}")
            n = len(prompts)
    elif handle.fake is not None:
        prompts = fake_prompts(n, args.fake_vocab)
    assignment = partition_prompts(n, members, args.seed)
    log("prompt shares: " + ", ".join(f"{m.name}={len(assignment[m.name])}" for m in members))

    # ---- members ----------------------------------------------------------------------------------
    member_info: dict = {}
    bs = max(1, int(args.batch_size))
    relabel_every = max(1, int(args.relabel_every))
    for mi, m in enumerate(members):
        pids = assignment[m.name]
        if not pids:
            log(f"[{m.name}] no prompts (share {m.share}); skipped")
            continue
        g = torch.Generator().manual_seed(int(args.seed) * 1000 + mi)
        policy = m.make_policy(L, expert_p, g)
        own = m.label_source == "own_final"
        rec = TraceRecorder(out_dir, m.name, mask_index=handle.mask_index, spec=spec, proj=proj,
                            keep_ratio=args.keep_ratio if own else (args.keep_ratio_reference if m.kind == "x" else args.keep_ratio_others),
                            snapshot_f=snapshot_f, snapshot_after_max_batch=not args.no_snapshot_max_batch,
                            label_source=m.label_source, expert_p=expert_p, policy_name=policy.name,
                            model_name=handle.name, seed=args.seed,
                            meta_extra={"member_spec": m.name, "share": m.share, "member_budget": m.budget, "sampling": sampling_config()})
        tail_rec = None
        if not own and not args.no_tails:
            tail_rec = TraceRecorder(out_dir, f"{m.name}_tail", mask_index=handle.mask_index, spec=spec, proj=proj,
                                     keep_ratio=args.keep_ratio, snapshot_f=snapshot_f,
                                     snapshot_after_max_batch=not args.no_snapshot_max_batch,
                                     label_source="own_final", expert_p=expert_p, policy_name=f"fixed{expert_p}",
                                     model_name=handle.name, seed=args.seed, is_tail=True,
                                     meta_extra={"origin_member": m.name})
        t_m = time.time()
        f0, e0 = forward.calls, expert_forward.calls
        relabel_stats: dict = {}
        nfes: list[int] = []
        batches = [pids[i : i + bs] for i in range(0, len(pids), bs)]
        for bi, rows in enumerate(batches):
            init = initial_state(handle, prompts, rows, L)
            rec.bind_rows(rows)
            res = sample(forward, policy, mask_index=handle.mask_index, budget=m.budget, device=handle.device,
                         init=init, recorder=rec, generator=g)
            nfes.append(res.nfe)
            if not own and (bi + 1) % relabel_every == 0:
                _relabel_pending(rec, tail_rec, expert_forward, expert_p=expert_p, mask_index=handle.mask_index,
                                 device=handle.device, batch_size=int(args.relabel_batch), stats=relabel_stats)
            log(f"[{m.name}] batch {bi + 1}/{len(batches)} nfe={res.nfe} files={rec.n_files} pending={len(rec._pending)}")
        if not own:
            _relabel_pending(rec, tail_rec, expert_forward, expert_p=expert_p, mask_index=handle.mask_index,
                             device=handle.device, batch_size=int(args.relabel_batch), stats=relabel_stats)
        info = rec.stats()
        info.update({"policy": policy.name, "kind": m.kind, "param": m.param, "budget": m.budget, "share": m.share,
                     "n_prompts": len(pids), "prompt_ids": pids, "nfe_mean": sum(nfes) / len(nfes),
                     "forwards": forward.calls - f0, "expert_forwards": (expert_forward.calls - e0) if expert_forward is not forward else None,
                     "relabel": relabel_stats, "seconds": round(time.time() - t_m, 1)})
        member_info[m.name] = info
        if tail_rec is not None:
            tinfo = tail_rec.stats()
            tinfo.update({"origin": m.name, "budget": None, "share": 0.0, "n_prompts": tail_rec._next_tail_id})
            member_info[f"{m.name}_tail"] = tinfo
        log(f"[{m.name}] done: files={info['files']} positions={info['positions']} positives={info['positives']} "
            f"forwards={info['forwards']} relabel={relabel_stats} tails={member_info.get(m.name + '_tail', {}).get('files', 0)}")

    manifest = {
        "args": vars(args), "model": handle.name, "length": L, "mask_index": handle.mask_index, "d_model": handle.d_model,
        "expert_p": expert_p, "feature_spec": spec.to_dict(), "feature_dim": spec.dim(), "hidden_available": aux_ok,
        "projection": proj_info, "members": member_info, "n_prompts": n, "prompt_source": args.prompts,
        "forwards": {"calls": forward.calls, "row_forwards": forward.rows, "projection_calls": proj_forwards},
        "notes": notes, "seconds": round(time.time() - t0, 1), "seed": args.seed,
    }
    write_manifest(out_dir, manifest)
    summary = {
        "out": os.path.abspath(out_dir), "model": handle.name, "n_prompts": n, "feature_dim": spec.dim(),
        "hidden": hidden, "projection_sha": proj_info["sha"],
        "members": {k: {"files": v["files"], "positions": v["positions"], "positives": v["positives"],
                        "labelled": v["labelled"], "trajectories": v["trajectories"], "label_source": v["label_source"]}
                    for k, v in member_info.items()},
        "forwards": forward.calls, "row_forwards": forward.rows, "seconds": manifest["seconds"], "notes": notes,
    }
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    add_sampling_args(p)
    p.add_argument("--out", required=True, help="run directory (member subdirectories + manifest.json)")
    p.add_argument("--prompts", default=None, help="jsonl of {'text'} or {'ids'}; none = unconditional all-mask starts")
    p.add_argument("--prefix-len", type=int, default=256)
    p.add_argument("--n-prompts", type=int, default=64)
    p.add_argument("--members", default=DEFAULT_MEMBERS)
    p.add_argument("--expert-p", type=int, default=8, help="the labelling expert E_p (8 everywhere; others are ablations)")
    p.add_argument("--keep-ratio", type=float, default=0.3, help="keep-by-ratio for expert traces and tails")
    p.add_argument("--keep-ratio-others", type=float, default=0.0, help="keep-by-ratio for relabelled members")
    p.add_argument("--keep-ratio-reference", type=float, default=0.15,
                   help="keep-by-ratio for x<p> members (the expert-relabelled reference states the tv gate's fl_off reads: "
                        "a uniform sample over the trajectory, not only the snapshot steps, which sit mostly in the first 8%%)")
    p.add_argument("--snapshot-f", default="0.1,0.3,0.5,0.75")
    p.add_argument("--no-snapshot-max-batch", action="store_true", help="disable the snapshot after a row's largest commit")
    p.add_argument("--relabel-batch", type=int, default=16)
    p.add_argument("--relabel-every", type=int, default=16, help="relabel pending states every N trajectory batches (bounds memory)")
    p.add_argument("--proj", default="fit", help="fit | random | path to a projection.pt to reuse")
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--proj-rows", type=int, default=8, help="rows of the E_8 run the PCA sample is taken from")
    p.add_argument("--no-hidden", action="store_true", help="confidence-only features")
    p.add_argument("--no-mamba", action="store_true")
    p.add_argument("--cross-step", action="store_true")
    p.add_argument("--no-tails", action="store_true")
    add_label_dtype_arg(p)
    p.add_argument("--json", action="store_true", help="print the summary line only (no per-member table on stderr)")
    args = p.parse_args(argv)
    apply_sampling_args(args)
    summary = run_collection(args)
    if not args.json:
        for k, v in summary["members"].items():
            log(f"  {k:24s} files={v['files']:6d} positions={v['positions']:9d} positives={v['positives']:9d} "
                f"labelled={v['labelled']:9d} {v['label_source']}")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
