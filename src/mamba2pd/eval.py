"""Benchmark and closed-loop evaluation entry point: decode a frozen DiffMamba/MDLM checkpoint (or the CPU
fake model) under a commit policy and a hard forward-pass budget, score the samples with GPT-2 Large and
print ONE JSON line on stdout (everything else goes to stderr). `gen_ppl` is the last field of that line
and the outerloop metric (.outerloop.yaml); the default invocation is the benchmark and is unchanged:

    python -m mamba2pd.eval --json                      # uniform schedule, budget 32, 64 unconditional samples
    python -m mamba2pd.eval --json --policy threshold --tau 0.9 --budget 64
    python -m mamba2pd.eval --json --policy controller --controller-ckpt ctrl.pt --cap 32 --budget 32
    python -m mamba2pd.eval --json --policy controller --controller-ckpt ctrl.pt --record-dir RUN --record-member ctrl_r1
    python -m mamba2pd.eval --json --policy oracle --oracle-p 8 --cap 32          # D3: the executed EGP oracle
    python -m mamba2pd.eval --fake --fake-length 32 --batch-size 4 --n-samples 8   # CPU smoke test, seconds

Policies (docs/01 §3.5): the controller-free references (uniform = the fixed L/K benchmark baseline, fixed
= E_p, threshold = Fast-dLLM, klass, random_rate, noisy), the hindsight oracle run *as a policy* (its
target is E_{oracle_p} started from the same initial state, so on the real model it is the D3 upper
bound), and the learned controller. The controller is deployed as "schedule floor + capped extras"
(policy.FloorPlusExtras: the uniform floor ranked by controller score plus at most --cap locks above the
lock threshold; --no-floor drops the floor, --cap none the cap). --beta wraps it in a DAgger roll-in
mixture with the expert (UniformSchedule under the floor, else FixedRate(expert_p)).

Prompts: without --prompts every row starts all-mask (the benchmark); with --prompts (a jsonl written by
mamba2pd.make_prompts) the first --prefix-len tokens are committed before decoding and the JSON adds
`gen_ppl_cont`, the generative perplexity of the continuation text alone.

Recording: --record-dir writes the visited pre-commit states as contract-format traces through
trace.TraceRecorder, so a controller's own rollouts can be expert-relabelled for the G gate (expert-
relabelled false-lock rate of its extras) and aggregated into the next DAgger round. Label source:
`expert_e8` for controller/mixture rollouts (pending states are relabelled here with E_{expert_p}
resumed from each state, never with the rollout's own final output: §3.5 self-confirmation trap),
`own_final` for the expert itself (fixed p = expert_p under a sufficient budget), `none` otherwise.
Features are the controller's own spec + projection when one runs; otherwise hidden + Mamba groups
need --aux (and --projection for the hidden group) and fall back to confidence-only features.

Fake mode: the CPU FakeDenoiser keys its "document" on the batch row, so the forward is wrapped row-wise
(expert.rowwise_forward), as every fake-mode CLI does. Consequently the deterministic unconditional
baseline decodes the same document in every row and reports n_distinct = 1. On the real model the same
field is what D0/distinct must verify: all-mask starts with argmax commits are deterministic per row,
so distinct samples can only come from prompts (or from kernel non-determinism, which the field exposes).

Memory: the sampler keeps one logp [B, L, V] (3.3 GB at 16 x 1024 x 50257 float32) plus the previous
step's; nothing here stacks them. Traces store float16 features at masked positions only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from typing import Callable, Optional

import torch

from mamba2pd.common import (add_label_dtype_arg, add_model_args, add_sampling_args, apply_sampling_args, build_model, initial_state, label_forward,
                             load_prompts, log)
from mamba2pd.features import FeatureSpec, Projection
from mamba2pd.policy import (KLASS, AcceptanceCostRate, AnchorGrow, BisectionOrder, ConfidenceThreshold, DependencyGate, DUSBlocks, DUSPostFilter, EntropyBounded, EntropyThreshold, LowDiscrepancyOrder, PlanPartition, SegmentSplit, FixedRate, FloorPlusExtras, InterferenceBudget, Mixture,
                             Noisy, OraclePolicy,
                             Policy, RandomOrder, RandomRate, UniformSchedule, expert_budget)
from mamba2pd.sampler import SampleResult, State, StepView, sample, sample_continuous, sample_remdm, sampling_config

POLICIES = ("uniform", "threshold", "fixed", "klass", "eb", "ethr", "bisect", "random_rate", "random_order", "noisy", "oracle", "controller", "interference", "acceptance_cost",
            "order_rl", "dus_blocks", "dus_filter", "plan_partition", "lowdisc", "split", "anchor_grow")
LABEL_SOURCES = ("auto", "own_final", "expert_e8", "none")


def _int_or_none(s: str) -> Optional[int]:
    """argparse type for --cap: an integer, or none/inf/-1 for "no cap"."""
    if s.strip().lower() in ("none", "null", "inf", "-1", ""):
        return None
    return int(s)


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(",") if x.strip())


def _member_name(policy_name: str) -> str:
    """A filesystem-friendly member directory name derived from the policy name."""
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", policy_name).strip("_") or "run"


# --------------------------------------------------------------------------------------------------
# recorders
# --------------------------------------------------------------------------------------------------
class _RunStats:
    """Sampler recorder that accumulates per-step commit statistics across batches without keeping
    any tensor of a StepView alive (a view holds the full logp). `probs_getter` returns the
    controller's last lock probabilities so the number of positions it *wanted* to lock can be
    compared with the extras the deployment rule let through (how much the cap bites). Per-step rates
    are per ACTIVE row-step (a row that still has masks), matching dagger.RolloutStats."""

    def __init__(self, probs_getter: Optional[Callable[[], Optional[torch.Tensor]]] = None, lock_p: float = 0.95):
        self.lock_p, self.probs_getter = float(lock_p), probs_getter
        self.commits: list[list[int]] = []      # per batch: commits per step, summed over rows
        self.rows: list[int] = []               # per batch: number of rows
        self.commit_total = self.forced_total = self.extras_total = self.want_total = 0
        self.extras_steps = self.want_steps = 0  # row-steps over which extras / wants were observed
        self.row_steps = 0
        self.learner_rows = self.choice_rows = 0
        self._cur: list[int] = []
        self._cur_rows = 0

    def on_step(self, view: StepView) -> None:
        B = view.batch_size
        self._cur_rows = B
        n_commit = int(view.commit.sum().item())
        self._cur.append(n_commit)
        self.commit_total += n_commit
        self.forced_total += int(view.forced.sum().item())
        self.row_steps += B
        # The sampler force-commits everything at the last step of the budget WITHOUT calling the policy,
        # so `extras` / `policy_choice` / `last_probs` still hold the previous step's decision there. Commits
        # and forced commits are this step's and always count; the policy's own tallies skip that step.
        ran = view.step < view.budget - 1
        if ran and view.extras is not None:
            self.extras_total += int(view.extras.sum().item())
            self.extras_steps += B
        if ran and view.policy_choice is not None:
            self.learner_rows += int(view.policy_choice.sum().item())
            self.choice_rows += B
        if ran and self.probs_getter is not None:
            p = self.probs_getter()
            if p is not None:
                self.want_total += int(((p > self.lock_p) & view.masked).sum().item())
                self.want_steps += B

    def on_end(self, tokens: torch.Tensor, nfe: int) -> None:
        self.commits.append(self._cur)
        self.rows.append(self._cur_rows)
        self._cur, self._cur_rows = [], 0

    def summary(self) -> dict:
        n_steps = max((len(c) for c in self.commits), default=0)
        per_step: list[float] = []
        for s in range(n_steps):
            num = sum(c[s] for c in self.commits if s < len(c))
            den = sum(r for c, r in zip(self.commits, self.rows) if s < len(c))
            per_step.append(round(num / max(den, 1), 3))
        out = {
            "commits_per_step": per_step,
            "commits_total": self.commit_total,
            "forced_frac": round(self.forced_total / max(self.commit_total, 1), 4),
            "extras_per_step": round(self.extras_total / self.extras_steps, 4) if self.extras_steps else None,
            "extras_total": self.extras_total if self.extras_steps else None,
            "want_per_step": round(self.want_total / self.want_steps, 4) if self.want_steps else None,
            "learner_frac": round(self.learner_rows / self.choice_rows, 4) if self.choice_rows else None,
        }
        return out


class _FanOut:
    """Forward the recorder protocol to several recorders (the stats recorder and the trace recorder)."""

    def __init__(self, *recorders):
        self.recorders = [r for r in recorders if r is not None]

    def on_step(self, view: StepView) -> None:
        for r in self.recorders:
            r.on_step(view)

    def on_end(self, tokens: torch.Tensor, nfe: int) -> None:
        for r in self.recorders:
            r.on_end(tokens, nfe)


# --------------------------------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------------------------------
def _peek_controller_spec(path: str) -> FeatureSpec:
    """The feature spec stored in a controller checkpoint (contract format), read before the model is
    loaded so we know whether hidden-state hooks must be attached."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return FeatureSpec.from_dict(ck["feature_spec"])


def _spec_needs_aux(spec: FeatureSpec) -> bool:
    return bool((spec.hidden and spec.proj_dim > 0) or spec.mamba or spec.cross_step)


class PolicyBuilder:
    """Builds the policy named by the CLI args. `for_batch(init, expert_forward)` returns the policy to
    run on one batch: the same object for every policy except the oracle, whose target E_{oracle_p}(s_0)
    is decoded from that batch's initial state first (those forwards are counted in `oracle_forwards`,
    not in the run's NFE: they are the hindsight the oracle is allowed)."""

    def __init__(self, args, length: int, generator: torch.Generator, device, mask_index: int, ssd_modules=None):
        self.args, self.L, self.g, self.device, self.mask_index = args, int(length), generator, device, int(mask_index)
        self.ssd_modules = ssd_modules    # hooks.AuxCapture.ssd_modules, for the SSD dependency gate
        self.controller = None            # the ControllerPolicy, if any (exposes last_probs)
        self.spec: Optional[FeatureSpec] = None
        self.proj: Optional[Projection] = None
        self.round: Optional[int] = None
        self.oracle_forwards = 0
        self.config: dict = {"kind": args.policy}
        self.policy: Optional[Policy] = self._build()   # None for the oracle: built per batch
        self.config["name"] = self.name

    @property
    def name(self) -> str:
        return self.policy.name if self.policy is not None else OraclePolicy.name

    def _build(self) -> Optional[Policy]:
        pol = self._build_base()
        a = self.args
        if getattr(a, "extras", False):
            if a.policy not in ("threshold", "klass", "eb"):
                raise ValueError("--extras applies to the training-free rules threshold / klass / eb")
            self.config.update(extras=True, cap=a.cap)
            pol = FloorPlusExtras(pol, cap=a.cap, generator=self.g, floor=True)
        if getattr(a, "gate_delta", None) is not None:
            if pol is None:
                raise ValueError("--gate-delta does not apply to the oracle policy")
            self.config.update(gate_delta=float(a.gate_delta), gate_keep_min=int(a.gate_keep_min), gate_kind=a.gate_kind,
                               gate_refill=bool(a.gate_refill), gate_eos_id=int(a.gate_eos_id))
            pol = DependencyGate(pol, float(a.gate_delta), int(a.gate_keep_min), kind=a.gate_kind, refill=bool(a.gate_refill),
                                 ssd_modules=self.ssd_modules, eos_id=int(a.gate_eos_id))
        return pol

    def _build_base(self) -> Optional[Policy]:
        a, cfg = self.args, self.config
        kind = a.policy
        if kind == "uniform":
            return UniformSchedule()
        if kind == "threshold":
            cfg["tau"] = a.tau
            return ConfidenceThreshold(a.tau)
        if kind == "fixed":
            cfg["p"] = a.p
            return FixedRate(a.p)
        if kind == "klass":
            cfg.update(tau=a.tau, tau_kl=a.tau_kl)
            return KLASS(a.tau, a.tau_kl)
        if kind == "eb":
            cfg["gamma"] = a.eb_gamma
            return EntropyBounded(a.eb_gamma)
        if kind == "ethr":
            cfg["eta"] = a.eta
            return EntropyThreshold(a.eta)
        if kind == "bisect":
            cfg["p"] = a.p
            return BisectionOrder(a.p)
        if kind == "order_rl":
            if not a.order_ckpt:
                raise ValueError("--policy order_rl needs --order-ckpt (scripts/order/train_order_rl.py)")
            from mamba2pd.order_rl import StochasticOrderPolicy, load_policy   # lazy: torch.nn module
            net, ib, extra = load_policy(a.order_ckpt, self.device)
            cfg.update(order_ckpt=os.path.abspath(a.order_ckpt), order_sample_eps=bool(a.order_sample_eps),
                       order_sample_commit=bool(a.order_sample_commit), order_extra=extra)
            return StochasticOrderPolicy(net, ib, prefix_len=int(a.prefix_len) if a.prompts else 0, cand=ib.cand, k_max=ib.k_max,
                                         sample_eps=bool(a.order_sample_eps), record=False,
                                         generator=torch.Generator().manual_seed(int(a.seed)),
                                         sample_commit=bool(a.order_sample_commit))
        if kind == "interference":
            if not a.order_model:
                raise ValueError("--policy interference needs --order-model (scripts/bench/order_probe.py --out JSON)")
            eps = float("inf") if a.ib_eps is None else float(a.ib_eps)
            cfg.update(order_model=os.path.abspath(a.order_model), ib_model=a.ib_model, ib_eps=eps, ib_priority=a.ib_priority,
                       ib_kmin=a.ib_kmin, ib_kmax=a.ib_kmax, ib_cand=a.ib_cand)
            return InterferenceBudget.from_probe(a.order_model, a.ib_model, eps=eps, priority=a.ib_priority, k_min=a.ib_kmin,
                                                 k_max=a.ib_kmax, cand=a.ib_cand)
        if kind == "acceptance_cost":
            if not a.order_model:
                raise ValueError("--policy acceptance_cost needs --order-model")
            span = self.L - (int(a.prefix_len) if a.prompts else 0)
            cfg.update(order_model=os.path.abspath(a.order_model), ib_model=a.ib_model, p=a.p,
                       acceptance_selection=a.acceptance_selection, pos_temp=a.pos_temp,
                       rate_schedule=a.rate_schedule, sched_gamma=a.sched_gamma, span=span, rep_defer=a.rep_defer)
            return AcceptanceCostRate.from_probe(a.order_model, a.ib_model, p=a.p,
                                                 selection=a.acceptance_selection, pos_temp=a.pos_temp,
                                                 schedule=a.rate_schedule, gamma=a.sched_gamma, span=span,
                                                 rep_defer=a.rep_defer)
        if kind == "random_rate":
            k_max = min(int(a.k_max), self.L)
            cfg.update(k_min=a.k_min, k_max=k_max)
            return RandomRate(a.k_min, k_max, generator=self.g)
        if kind == "random_order":
            cfg["p"] = a.p
            return RandomOrder(a.p, generator=self.g)
        if kind == "anchor_grow":
            prefix = int(a.prefix_len) if a.prompts else 0
            cfg.update(anchor_k=a.anchor_k, anchor_dir=a.anchor_dir)
            return AnchorGrow(a.anchor_k, a.anchor_dir, region_start=prefix, region_len=self.L - prefix)
        if kind == "plan_partition":
            if not a.order_model:
                raise ValueError("--policy plan_partition needs --order-model")
            cfg.update(order_model=os.path.abspath(a.order_model), ib_model=a.ib_model, plan_commit=a.plan_commit,
                       plan_sweeps=a.plan_sweeps)
            return PlanPartition.from_probe(a.order_model, a.ib_model, commit=a.plan_commit, sweeps=a.plan_sweeps,
                                            generator=self.g)
        if kind == "lowdisc":
            prefix = int(a.prefix_len) if a.prompts else 0
            cfg.update(prefix=prefix)
            return LowDiscrepancyOrder(prefix=prefix)
        if kind == "split":
            return SegmentSplit()
        if kind == "dus_blocks":
            prefix = int(a.prefix_len) if a.prompts else 0
            cfg.update(dus_block=a.dus_block, dus_base=a.dus_base, prefix=prefix)
            return DUSBlocks(a.dus_block, a.dus_base, prefix=prefix)
        if kind == "dus_filter":
            prefix = int(a.prefix_len) if a.prompts else 0
            block = self.L - prefix
            cfg.update(p=a.p, dus_g0=a.dus_g0, dus_span=block)
            return DUSPostFilter(a.p, block=block, g0=a.dus_g0, generator=self.g)
        if kind == "noisy":
            cfg.update(p=a.p, eps=a.noise_eps, k_extra=a.noise_k_extra)
            return Noisy(FixedRate(a.p), eps=a.noise_eps, k_extra=a.noise_k_extra, generator=self.g)
        if kind == "oracle":
            cfg.update(oracle_p=a.oracle_p, cap=a.cap, floor=a.floor)
            return None
        if kind == "controller":
            if not a.controller_ckpt:
                raise ValueError("--policy controller needs --controller-ckpt")
            from mamba2pd.controller import load_controller, make_policy   # lazy: owner B's module
            ctrl, spec, proj = make_policy(a.controller_ckpt, self.device, a.lock_p)
            self.controller, self.spec, self.proj = ctrl, spec, proj
            self.round = int(load_controller(a.controller_ckpt, "cpu")[3].get("round", 0))
            cfg.update(ckpt=os.path.abspath(a.controller_ckpt), lock_p=ctrl.lock_p, cap=a.cap, floor=a.floor,
                       lock_dropout=a.lock_dropout, feature_spec=spec.to_dict(), feature_dim=spec.dim(), round=self.round)
            pol: Policy = FloorPlusExtras(ctrl, cap=a.cap, lock_dropout=a.lock_dropout, generator=self.g, floor=a.floor)
            if a.beta is not None:
                expert = UniformSchedule() if a.floor else FixedRate(a.expert_p)
                cfg.update(beta=a.beta, expert=expert.name)
                pol = Mixture(expert, pol, a.beta, generator=self.g)
            return pol
        raise ValueError(f"unknown policy {kind!r} (choose from {', '.join(POLICIES)})")

    def for_batch(self, init: State, expert_forward) -> Policy:
        if self.policy is not None:
            return self.policy
        masked = init.masked(self.mask_index)
        budget = expert_budget(masked, self.args.oracle_p)
        res = sample(expert_forward, FixedRate(self.args.oracle_p), mask_index=self.mask_index, budget=budget,
                     device=self.device, init=State(x=init.x.clone(), step=0, budget=budget))
        self.oracle_forwards += res.nfe
        return OraclePolicy(res.tokens, cap=self.args.cap, floor=self.args.floor)

    def probs_getter(self) -> Optional[Callable[[], Optional[torch.Tensor]]]:
        if self.controller is None:
            return None
        ctrl = self.controller
        return lambda: ctrl.last_probs

    def feature_getter(self):
        """`feature_fn` for a TraceRecorder: reuse the features the ControllerPolicy already built this
        step instead of rebuilding them (and copying the [B, L, V] logits to do it)."""
        if self.controller is None:
            return None
        from mamba2pd.trace import controller_feature_fn   # lazy: owner A's module
        return controller_feature_fn(self.controller)


# --------------------------------------------------------------------------------------------------
# recording
# --------------------------------------------------------------------------------------------------
def _resolve_label_source(args, length: int) -> str:
    """'auto': expert_e8 for controller/mixture rollouts (relabelled here), own_final only when the
    trace policy IS the expert (fixed p = expert_p under a budget that never triggers the last-step
    dump), none otherwise. A fixed p = expert_p run under a too-small budget is relabelled instead of
    trusting its own final output (the dump would certify low-confidence commits)."""
    if args.label_source != "auto":
        return args.label_source
    if args.policy == "controller":
        return "expert_e8"
    if args.policy == "fixed" and int(args.p) == int(args.expert_p):
        if args.budget >= math.ceil(length / args.expert_p):
            return "own_final"
        log(f"fixed p={args.p} under budget {args.budget} < ceil({length}/{args.p}) is not the expert: expert_e8 labels")
        return "expert_e8"
    return "none"


def _record_features(args, builder: PolicyBuilder, handle, use_aux: bool, notes: list[str]) -> tuple[FeatureSpec, Optional[Projection]]:
    """Feature spec + projection for recording: the controller's own when one runs (so recorded features
    equal what it consumed), else hidden (needs --projection) and Mamba groups when hooks are on, else
    confidence-only."""
    if builder.spec is not None:
        return builder.spec, builder.proj
    if not use_aux:
        if args.projection:
            notes.append("hidden-state hooks unavailable: --projection ignored, confidence-only features")
        return FeatureSpec.confidence_only(), None
    proj = None
    if args.projection:
        from mamba2pd.trace import load_projection   # lazy: owner A's module
        proj = load_projection(args.projection, handle.device)
        if proj.d_model != handle.d_model:
            raise ValueError(f"projection {args.projection} is {proj.d_model}->{proj.k}, model d_model={handle.d_model}")
    return FeatureSpec(proj_dim=proj.k if proj is not None else 0, hidden=proj is not None, local=True, glob=True,
                       mamba=True, cross_step=False), proj


_STABILITY = [True]
_ROLLOUTS = [1]   # set from --stability-labels in main


def _relabel_pending(rec, forward, *, expert_p: int, mask_index: int, device, batch_size: int, stats: dict) -> int:
    """E_{expert_p}-relabel every pending state of the recorder (batched, bucketed by mask count) and
    write the records; returns the number written."""
    from mamba2pd.expert import relabel_pending_records   # lazy: owner A's module
    return relabel_pending_records(rec, forward, expert_p=expert_p, mask_index=mask_index, device=device,
                                   batch_size=batch_size, stats=stats, stability=_STABILITY[0], rollouts=_ROLLOUTS[0])


def _projection_into_run(proj: Optional[Projection], run_dir: str, source: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Save (or verify) `<run_dir>/projection.pt` so the run's traces carry the map that produced their
    hidden features; a different projection already there is an error (one run dir = one feature space)."""
    if proj is None:
        return None, None
    from mamba2pd.trace import load_projection, projection_sha, save_projection   # lazy
    path = os.path.join(run_dir, "projection.pt")
    sha = projection_sha(proj)
    if os.path.isfile(path):
        have = projection_sha(load_projection(path, "cpu"))
        if have != sha:
            raise ValueError(f"{path} holds a different projection (sha {have[:12]} vs {sha[:12]}); use another --record-dir")
        return os.path.abspath(path), sha
    if source and os.path.isfile(source) and os.path.abspath(source) != os.path.abspath(path):
        shutil.copyfile(source, path)
        return os.path.abspath(path), sha
    save_projection(proj, path)
    return os.path.abspath(path), sha


def _update_manifest(run_dir: str, member: str, member_info: dict, spec: FeatureSpec, proj_path: Optional[str],
                     proj_sha: Optional[str], handle, args) -> None:
    """Merge this member into `<run_dir>/manifest.json` (several eval runs may record into one run dir);
    the feature space must agree with what is already there."""
    from mamba2pd.trace import load_manifest, write_manifest   # lazy
    mpath = os.path.join(run_dir, "manifest.json")
    man = load_manifest(run_dir) if os.path.isfile(mpath) else {}
    if man.get("feature_spec") not in (None, spec.to_dict()):
        raise ValueError(f"{mpath} has feature_spec {man['feature_spec']} but this run records {spec.to_dict()}")
    if (man.get("projection") or {}).get("sha") not in (None, proj_sha):
        raise ValueError(f"{mpath} was recorded with projection sha {man['projection']['sha'][:12]}, this run uses {str(proj_sha)[:12]}")
    man.update({
        "model": handle.name, "length": handle.length, "mask_index": handle.mask_index, "d_model": handle.d_model,
        "expert_p": int(args.expert_p), "feature_spec": spec.to_dict(), "feature_dim": spec.dim(),
        "projection": {"mode": "controller" if args.policy == "controller" else ("file" if args.projection else None),
                       "path": proj_path, "sha": proj_sha, "source": os.path.abspath(args.projection) if args.projection else None},
        "seed": int(args.seed),
        "sampling": sampling_config(),
    })
    man.setdefault("members", {})[member] = member_info
    man.setdefault("counts", {})[member] = int(member_info["files"])
    man.setdefault("args", {})[member] = {k: (v if isinstance(v, (int, float, str, bool, list, tuple)) or v is None else str(v))
                                          for k, v in vars(args).items()}
    write_manifest(run_dir, man)


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    add_sampling_args(p)
    g = p.add_argument_group("run")
    g.add_argument("--policy", default="uniform", choices=POLICIES)
    g.add_argument("--budget", type=int, default=32, help="maximum forward passes per sequence")
    g.add_argument("--n-samples", type=int, default=64)
    g.add_argument("--aux", action="store_true", help="attach hidden-state hooks (automatic when the policy or the recording needs them)")
    g.add_argument("--json", action="store_true", help="print only the JSON result line on stdout")
    g.add_argument("--dump-samples", default="", help="optional path to write decoded samples (jsonl: id, prompt_id, nfe, ids, text)")
    g.add_argument("--dump-commits", default="", help="continuous mode: JSONL of committed position lists, one list per pass per sample")
    g.add_argument("--trace-out", default="", help="continuous mode: JSONL step trace of --trace-rows rows (mamba2pd.step_trace: per "
                   "pass the tokens written with log-prob, entropy, top-3 alternatives, the most confident skipped positions; "
                   "every changed redraw of the sweeps)")
    g.add_argument("--trace-rows", type=int, default=8, help="with --trace-out: trace the first N rows")
    g.add_argument("--gibbs-groups", choices=("stride", "random", "adaptive"), default="stride",
                   help="--gibbs-passes: groups of a sweep -- index mod passes (stride), a random equal partition (random), "
                        "or interference-aware greedy colouring from the latest entropies and --gibbs-group-model (adaptive)")
    g.add_argument("--gibbs-group-model", default="", help="pair-model JSON for --gibbs-groups adaptive (order_probe.py format)")
    g.add_argument("--gibbs-group-key", default="distance+entropies", help="model name inside --gibbs-group-model")
    g.add_argument("--remdm", choices=("off", "cap", "loop"), default="off",
                   help="decode with ReMDM instead of --policy (sampler.sample_remdm; --budget = steps; prompts required)")
    g.add_argument("--remdm-eta", type=float, default=0.02, help="ReMDM eta_cap (0.02 with loop, 0.04 with cap in the paper)")
    g.add_argument("--remdm-ton", type=float, default=0.55)
    g.add_argument("--remdm-toff", type=float, default=0.05)
    g.add_argument("--remdm-alpha-on", type=float, default=0.9)
    g.add_argument("--remdm-by", choices=("uniform", "conf", "entropy"), default="uniform",
                   help="which unmasked tokens ReMDM remasks: uniform (ReMDM), conf (ReMDM-conf), entropy (CaRE high_entropy)")
    g.add_argument("--span-rounds", type=int, default=0,
                   help="span revision rounds after the draft and sweeps (sampler._span_revise): rewrite the lowest-scored spans")
    g.add_argument("--span-len", type=int, default=16)
    g.add_argument("--span-count", type=int, default=4, help="spans rewritten per row per round")
    g.add_argument("--span-passes", type=int, default=8, help="passes that rewrite the spans")
    g.add_argument("--span-score-passes", type=int, default=8, help="spaced groups of the scoring forwards")
    g.add_argument("--span-score", choices=("pmi", "lp"), default="pmi",
                   help="pmi: how much the prompt supports each token (with minus without the prompt); lp: its log-prob")
    g.add_argument("--span-guidance", type=float, default=0.0, help="prompt guidance while rewriting the spans (2 forwards a pass)")
    g.add_argument("--ban-eos-before", type=int, default=0,
                   help="forbid end-of-text in the first K generated positions (their log-probs renormalised without it)")
    g.add_argument("--eos-ids", default="126081,126348", help="token ids --ban-eos-before removes (LLaDA's EOS / EOT)")
    g.add_argument("--prompts", default=None, help="jsonl of {'ids'} or {'text'} rows (mamba2pd.make_prompts); none = all-mask starts")
    g.add_argument("--prefix-len", type=int, default=256)
    g.add_argument("--variable-prefix", action="store_true",
                   help="keep each prompt's full length (task prompts with per-problem slots of 384 / 512 / 640 tokens); "
                        "--prefix-len is then the shortest slot and the block origin")
    g.add_argument("--no-gen-ppl", action="store_true", help="skip the GPT-2 Large Gen PPL (task runs score answers instead)")
    g.add_argument("--n-prompts", type=int, default=None, help="prompts to decode (default: --n-samples)")
    g.add_argument("--continuous", action="store_true", help="keep the batch full: evict finished rows and admit the next prompt (benchmark path; no recording)")
    g.add_argument("--seq-within-pass", action="store_true",
                   help="--continuous: commit each pass's selected positions one at a time in index order with a fresh forward "
                        "each (exact within-pass conditionals; an upper bound for learned same-pass coupling, ~p x the forwards)")
    g.add_argument("--gibbs-passes", type=int, default=0,
                   help="--continuous: after decoding, one systematic blocked-Gibbs sweep of this many forwards over the "
                        "generated positions (forward r remasks and redraws those at index r mod k, k apart)")
    g.add_argument("--gibbs-rep-guard", type=int, default=0,
                   help="--gibbs-passes: reject a sweep redraw that would raise the repeated continuation n-grams of the "
                        "n windows containing it (keep the old token); n = this value, 0 = off")
    g.add_argument("--gibbs-sweeps", type=int, default=1,
                   help="--gibbs-passes: number of sweeps run one after another (each redraws every generated position once)")
    g.add_argument("--gibbs-temperature", type=float, default=None,
                   help="--gibbs-passes: sampling temperature of the sweep redraws (default: the decoding temperature); "
                        "top-p / top-k unchanged")
    g.add_argument("--gibbs-top-p", type=float, default=None,
                   help="--gibbs-passes: top-p of the sweep redraws (default: the decoding top-p; min-p is off in the sweeps "
                        "when this is set). 1.0 at --gibbs-temperature 1.0 redraws from the model's own conditional")
    g.add_argument("--gibbs-accept-policy", default="",
                   help="a keep / reject policy for the sweeps' redraws (mamba2pd.revise_policy, trained by scripts/llada/rl_revise.py; RL plan, docs/13 2026-12-03); greedy: keep a redraw if the logit > 0")
    g.add_argument("--guidance", type=float, default=0.0,
                   help="--continuous: classifier-free guidance by the prompt in every decoding pass, log_softmax(lp + w (lp - "
                        "lp_u)) with lp_u the forward with the prompt masked; w = this value, 0 = off; 2 forwards per pass")
    g.add_argument("--stages", type=int, default=1,
                   help="--continuous: decode the continuation in this many contiguous stages, left to right, budget / S "
                        "passes each, the policy's schedule restarted per stage (1 = off)")
    g.add_argument("--gibbs-guidance", type=float, default=0.0,
                   help="--gibbs-passes: the same prompt guidance in every sweep forward (2 forwards each); 0 = off")
    g = p.add_argument_group("policy parameters")
    g.add_argument("--gold", action="store_true",
                   help="no decoding: score the real continuation of every prompt (the rest of its block in the prompt file's "
                        "bin: source) -- the reference Gen PPL / text statistics for the sampled arms")
    g.add_argument("--tau", type=float, default=0.9, help="threshold / klass confidence threshold")
    g.add_argument("--tau-kl", type=float, default=0.05, help="klass KL threshold")
    g.add_argument("--eb-gamma", type=float, default=1.0, help="eb (entropy-bounded) cumulative-entropy budget per step, nats")
    g.add_argument("--eta", type=float, default=0.5, help="ethr: commit every masked position with entropy < eta nats (dParallel's rule)")
    g.add_argument("--order-model", default="", help="interference: the order_probe.py JSON with the fitted pair model")
    g.add_argument("--ib-model", default="distance+entropies", help="interference: which fitted pair model of --order-model")
    g.add_argument("--ib-eps", type=float, default=None, help="interference: budget on the predicted pairwise interference per step (none = inf)")
    g.add_argument("--ib-priority", default="random", choices=("random", "hard", "easy", "low_cost"),
                   help="interference: candidate order (random = sampler rank; hard/easy = highest/lowest entropy; "
                        "low_cost = least predicted outgoing disturbance to other masked positions)")
    g.add_argument("--ib-kmin", type=int, default=1, help="interference: commits per step accepted regardless of the budget")
    g.add_argument("--ib-kmax", type=int, default=64, help="interference: max commits per step")
    g.add_argument("--ib-cand", type=int, default=128, help="interference: candidates considered per row per step (by priority)")
    g.add_argument("--acceptance-selection", choices=("random", "greedy", "soft", "anti"), default="greedy",
                   help="acceptance_cost: random p positions, or random first position followed by minimum incremental pair cost "
                        "(greedy) or by draws with probability ~ cost ** (-1 / --pos-temp) (soft)")
    g.add_argument("--anchor-k", type=int, default=4, help="anchor_grow: heads per block (or per generation region without blocks)")
    g.add_argument("--anchor-dir", choices=("right", "left"), default="right", help="anchor_grow: direction each head grows")
    g.add_argument("--pos-temp", type=float, default=1.0, help="acceptance_cost soft: position temperature (0 = greedy, large = random)")
    g.add_argument("--rate-schedule", choices=("flat", "power"), default="flat",
                   help="acceptance_cost: commits per pass, flat --p, or power: committed fraction after pass t of K = (t/K)**--sched-gamma")
    g.add_argument("--sched-gamma", type=float, default=1.0, help="acceptance_cost power schedule exponent (> 1: few commits early)")
    g.add_argument("--rep-defer", type=int, default=0,
                   help="acceptance_cost: take positions whose proposal would repeat an n-gram of the committed continuation "
                        "last (n = this value, 0 = off)")
    g.add_argument("--plan-commit", choices=("random", "separator", "min_cost", "max_size"), default="random",
                   help="plan_partition: which planned group to commit each pass")
    g.add_argument("--plan-sweeps", type=int, default=0, help="plan_partition: local-search sweeps after the greedy partition")
    g.add_argument("--dus-block", type=int, default=32, help="dus_blocks: DUS block size B, a power of --dus-base")
    g.add_argument("--dus-base", type=int, default=2, help="dus_blocks: DUS dilation base a")
    g.add_argument("--dus-g0", type=int, default=None, help="dus_filter: initial gap g0 (default: continuation length / --p)")
    g.add_argument("--order-ckpt", default="", help="order_rl: a scripts/order/train_order_rl.py checkpoint")
    g.add_argument("--order-sample-eps", action="store_true", help="order_rl: draw log eps as in training (default: its mean)")
    g.add_argument("--order-sample-commit", action="store_true",
                   help="order_rl: sample rule-relative commit edits as in training (default: threshold at 0.5)")
    g.add_argument("--gate-delta", type=float, default=None,
                   help="H5 dependency gate: defer a commit candidate whose SSD-dual-form dependency with an already kept, "
                        "higher-scored candidate exceeds this (mamba2pd.ssd; needs the DiffuMamba base); None = off")
    g.add_argument("--gate-eos-id", type=int, default=50256,
                   help="dependency gate: the EOS id whose adjacent pairs never conflict (GPT-2 50256; LLaDA 126081)")
    g.add_argument("--gate-keep-min", type=int, default=1, help="candidates the dependency gate always lets through per row")
    g.add_argument("--gate-kind", default="ssd", choices=["ssd", "distance"],
                   help="dependency of the gate: the SSD dual form, or distance (a pair conflicts when |i-j| < --gate-delta)")
    g.add_argument("--gate-refill", action="store_true",
                   help="replace every deferred candidate by the best other non-conflicting masked position (same commit count)")
    g.add_argument("--extras", action="store_true",
                   help="threshold / klass / eb as the EXTRA-lock rule on top of the schedule floor (FloorPlusExtras, same "
                        "deployment as the controller: --floor-mode / --floor-by / --cap apply): the training-free baselines")
    g.add_argument("--p", type=int, default=8, help="fixed / noisy / acceptance_cost positions per pass")
    g.add_argument("--k-min", type=int, default=1, help="random_rate")
    g.add_argument("--k-max", type=int, default=128, help="random_rate (clamped to the length)")
    g.add_argument("--noise-eps", type=float, default=0.1, help="noisy: per-row probability of forced low-confidence commits")
    g.add_argument("--noise-k-extra", type=int, default=2, help="noisy: forced commits per affected row")
    g.add_argument("--oracle-p", type=int, default=8, help="oracle target = E_p decoded from the same start")
    g.add_argument("--expert-p", type=int, default=8, help="labelling expert E_p (relabelling, mixture expert, own_final rule)")
    add_label_dtype_arg(g)
    g.add_argument("--controller-ckpt", default="", help="controller checkpoint (mamba2pd.controller.save_controller)")
    g.add_argument("--lock-p", type=float, default=None, help="controller lock threshold (default: the checkpoint's, 0.95)")
    g.add_argument("--cap", type=_int_or_none, default=32, help="max extra locks per row per step above the floor (none = uncapped); also the oracle's cap")
    g.add_argument("--floor", action=argparse.BooleanOptionalAction, default=True, help="schedule floor ranked by the controller (FloorPlusExtras); --no-floor = threshold locks only")
    g.add_argument("--lock-dropout", type=float, default=0.0, help="drop each extra lock with this probability (roll-in exploration)")
    g.add_argument("--beta", type=float, default=None, help="wrap the controller in a per-row per-step beta-mixture with the expert (DAgger roll-in)")
    g = p.add_argument_group("recording")
    g.add_argument("--record-dir", default=None, help="write visited pre-commit states as traces into this run dir")
    g.add_argument("--record-member", default=None, help="member (sub-directory) name; default derived from the policy name")
    g.add_argument("--keep-ratio", type=float, default=0.3)
    g.add_argument("--snapshot-f", default="0.1,0.3,0.5,0.75")
    g.add_argument("--label-source", default="auto", choices=LABEL_SOURCES)
    g.add_argument("--projection", default=None, help="projection.pt for hidden features when no controller runs (needs --aux)")
    g.add_argument("--relabel-batch", type=int, default=None, help="expert batch size for relabelling (default: --batch-size)")
    return p


def _gold_blocks(prompt_path: str, prompts, length: int, prefix_len: int) -> torch.Tensor:
    """The full source blocks of the prompts: rows of the prompt jsonl carry `source` = "bin:<packed uint16 token
    stream>" and `source_index` = block index (make_prompts.iter_bin), so block i is tokens[i*L:(i+1)*L] and the
    prompt is its first prefix_len tokens (checked). Returns [n, L] long."""
    import numpy as np
    rows = [json.loads(line) for line in open(prompt_path) if line.strip()]
    rows = [r for r in rows if len(r.get("ids", [])) >= prefix_len][: len(prompts)]
    if len(rows) != len(prompts):
        raise ValueError(f"--gold: {len(rows)} usable rows in {prompt_path} but {len(prompts)} prompts loaded")
    streams: dict = {}
    out = torch.empty(len(rows), length, dtype=torch.long)
    for k, r in enumerate(rows):
        src = str(r.get("source", ""))
        if not src.startswith("bin:") or "source_index" not in r:
            raise ValueError(f"--gold needs prompts from a bin: source with source_index; row {k} has source {src!r}")
        path = src[len("bin:"):]
        if path not in streams:
            streams[path] = np.memmap(path, dtype=np.uint16, mode="r")
        i = int(r["source_index"])
        block = torch.from_numpy(np.array(streams[path][i * length : (i + 1) * length], dtype=np.int64))
        if block.numel() != length:
            raise ValueError(f"--gold: block {i} of {path} is short ({block.numel()} < {length})")
        if block[:prefix_len].tolist() != list(r["ids"][:prefix_len]):
            raise ValueError(f"--gold: block {i} of {path} does not start with prompt row {k}'s ids")
        out[k] = block
    return out


def _accept_factory(path: str):
    """sample_continuous's gibbs_accept for --gibbs-accept-policy: the trained AcceptPolicy in greedy mode, or None."""
    if not path:
        return None
    from mamba2pd.revise_policy import AcceptPolicy, PolicyHook
    state = torch.load(path, map_location="cpu", weights_only=True)
    pol = AcceptPolicy(hidden=int(state.get("hidden", 32)), bias=float(state.get("bias", 4.0)))
    pol.load_state_dict(state["state_dict"])
    pol.eval()
    return lambda gen_mask: PolicyHook(pol, gen_mask.cpu(), mode="greedy")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    apply_sampling_args(args)
    _STABILITY[0] = bool(getattr(args, "stability_labels", True))
    _ROLLOUTS[0] = max(1, int(getattr(args, "label_rollouts", 1)))
    t0 = time.time()
    torch.manual_seed(args.seed)
    notes: list[str] = []

    ctrl_spec = _peek_controller_spec(args.controller_ckpt) if args.policy == "controller" and args.controller_ckpt else None
    policy_needs_aux = ctrl_spec is not None and _spec_needs_aux(ctrl_spec)
    want_aux = bool(args.aux or policy_needs_aux or (args.record_dir and args.projection))
    want_ssd = getattr(args, "gate_delta", None) is not None and getattr(args, "gate_kind", "ssd") == "ssd"
    handle = build_model(args, want_aux=want_aux or want_ssd, want_ssd=want_ssd)
    want_aux = want_aux or want_ssd
    use_aux = want_aux and handle.forward_aux is not None
    if policy_needs_aux and not use_aux:
        raise RuntimeError("the controller's features need hidden-state hooks but they could not be attached")
    if want_aux and not use_aux:
        notes.append("hidden-state hooks unavailable on this model")
    forward = handle.forward_aux if use_aux else handle.forward_plain
    expert_forward = label_forward(handle.forward_plain, args.label_dtype, handle, notes)
    if handle.fake is not None:
        from mamba2pd.expert import rowwise_forward   # lazy: owner A's module
        forward, expert_forward = rowwise_forward(forward), rowwise_forward(expert_forward)
        notes.append("fake mode: row-wise forward (every row decodes document 0)")
    L, device = handle.length, handle.device

    # ---- prompts and rows -------------------------------------------------------------------------
    n_prompts = int(args.n_prompts) if args.n_prompts is not None else int(args.n_samples)
    prompts = load_prompts(args.prompts, handle, int(args.prefix_len), n_prompts, variable=bool(getattr(args, "variable_prefix", False)))
    if prompts is not None and max(len(p_) for p_ in prompts) >= L:
        raise ValueError(f"a prompt of {max(len(p_) for p_ in prompts)} tokens leaves nothing to generate at length {L}")
    if prompts is not None:
        if not prompts:
            raise ValueError(f"no prompt in {args.prompts} has >= {args.prefix_len} tokens")
        if int(args.prefix_len) >= L:
            raise ValueError(f"--prefix-len {args.prefix_len} must be < length {L}")
        if len(prompts) < n_prompts:
            log(f"only {len(prompts)} prompts of >= {args.prefix_len} tokens in {args.prompts}; decoding {len(prompts)}")
        n_rows = len(prompts)
        prefix_len = int(args.prefix_len)
    else:
        n_rows, prefix_len = int(args.n_samples), 0
    bs = max(1, int(args.batch_size))
    batches = [range(i, min(i + bs, n_rows)) for i in range(0, n_rows, bs)]

    # ---- policy -----------------------------------------------------------------------------------
    generator = torch.Generator().manual_seed(int(args.seed))
    builder = PolicyBuilder(args, L, generator, device, handle.mask_index,
                            ssd_modules=getattr(handle.capture, "ssd_modules", None))
    log(f"model {handle.name} L={L} policy={builder.name} budget={args.budget} rows={n_rows} batches={len(batches)} aux={use_aux}")

    # ---- recording --------------------------------------------------------------------------------
    rec = None
    label_source = None
    relabel_stats: dict = {}
    spec = proj = proj_path = proj_sha = None
    member = None
    if args.record_dir:
        from mamba2pd.trace import TraceRecorder   # lazy: owner A's module
        label_source = _resolve_label_source(args, L)
        spec, proj = _record_features(args, builder, handle, use_aux, notes)
        member = args.record_member or _member_name(builder.name)
        os.makedirs(args.record_dir, exist_ok=True)
        # a controller's projection is saved from memory; a --projection file is copied only when it is the one used
        proj_path, proj_sha = _projection_into_run(proj, args.record_dir, args.projection if builder.spec is None else None)
        rec = TraceRecorder(args.record_dir, member, mask_index=handle.mask_index, spec=spec, proj=proj,
                            keep_ratio=args.keep_ratio, snapshot_f=_floats(args.snapshot_f), label_source=label_source,
                            expert_p=int(args.expert_p), policy_name=builder.name, model_name=handle.name, seed=int(args.seed),
                            prob_getter=builder.probs_getter(), feature_fn=builder.feature_getter(),
                            meta_extra={"budget_arg": int(args.budget), "policy_config": builder.config, "prefix_len": prefix_len})
        log(f"recording -> {args.record_dir}/{member} label_source={label_source} features={spec.dim()} ({spec.to_dict()})")
    stats = _RunStats(builder.probs_getter(), builder.controller.lock_p if builder.controller is not None else 0.95)
    recorder = _FanOut(stats, rec)

    # ---- decode -----------------------------------------------------------------------------------
    # Warm-ups, excluded from sample_seconds: the first forward of a process pays ~26 s of kernel autotuning /
    # allocator growth on an L40S (docs/06 §2), and the controller's compiled feature kernel another ~26 s.
    if not args.gold and n_rows > 0 and handle.fake is None:
        t_w = time.time()
        with torch.no_grad():
            init_w = initial_state(handle, prompts, batches[0] if batches else range(0), L)
            xw = init_w.x.to(device)
            mw = xw == handle.mask_index
            out_w = forward(xw, mw.float().mean(dim=1, keepdim=True))
            from mamba2pd.sampler import _propose, _unpack_forward
            lp_w, _aux_w = _unpack_forward(out_w)
            _propose(lp_w, xw, mw)
            del out_w, lp_w, _aux_w, xw
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        log(f"base warm-up forward: {time.time() - t_w:.1f} s (excluded from sample_seconds)")
        notes.append(f"base warm-up forward {time.time() - t_w:.1f} s before timing")
    uses_local_kernel = (builder.controller is not None and builder.spec is not None and builder.spec.local) or args.policy == "eb"
    if uses_local_kernel and handle.fake is None:
        from mamba2pd.features import warm_up_local_kernel
        warm = warm_up_local_kernel(device)
        log(f"feature kernel warm-up: {warm:.1f} s (excluded from sample_seconds)")
        notes.append(f"feature kernel warm-up {warm:.1f} s before timing")
    t_s = time.time()
    all_tokens: list[torch.Tensor] = []
    nfe_rows: list[torch.Tensor] = []
    nfes: list[int] = []
    relabel_bs = int(args.relabel_batch) if args.relabel_batch else bs
    commit_order = [[] for _ in range(n_rows)] if (args.dump_commits and getattr(args, "remdm", "off") == "off") else None
    passes_per_row = None   # continuous: policy passes per row (differs from nfe_per_row under --seq-within-pass)
    if commit_order is not None and (not args.continuous or args.gold):
        raise ValueError("--dump-commits requires --continuous decoding")
    if getattr(args, "seq_within_pass", False) and (not args.continuous or args.gold):
        raise ValueError("--seq-within-pass requires --continuous decoding")
    if int(getattr(args, "gibbs_passes", 0) or 0) and (not args.continuous or args.gold):
        raise ValueError("--gibbs-passes requires --continuous decoding")
    if int(getattr(args, "gibbs_rep_guard", 0) or 0) and not int(getattr(args, "gibbs_passes", 0) or 0):
        raise ValueError("--gibbs-rep-guard requires --gibbs-passes")
    if int(getattr(args, "gibbs_sweeps", 1) or 1) != 1 and not int(getattr(args, "gibbs_passes", 0) or 0):
        raise ValueError("--gibbs-sweeps requires --gibbs-passes")
    if getattr(args, "gibbs_temperature", None) is not None and not int(getattr(args, "gibbs_passes", 0) or 0):
        raise ValueError("--gibbs-temperature requires --gibbs-passes")
    if getattr(args, "gibbs_top_p", None) is not None and not int(getattr(args, "gibbs_passes", 0) or 0):
        raise ValueError("--gibbs-top-p requires --gibbs-passes")
    guidance, gibbs_guidance = float(getattr(args, "guidance", 0.0) or 0.0), float(getattr(args, "gibbs_guidance", 0.0) or 0.0)
    if gibbs_guidance and not int(getattr(args, "gibbs_passes", 0) or 0):
        raise ValueError("--gibbs-guidance requires --gibbs-passes")
    if (guidance or gibbs_guidance) and (not args.continuous or args.gold or prefix_len <= 0
                                         or bool(getattr(args, "variable_prefix", False))):
        raise ValueError("--guidance / --gibbs-guidance need --continuous decoding of fixed-length prompts (--prefix-len > 0)")
    if int(getattr(args, "stages", 1) or 1) != 1 and (not args.continuous or args.gold):
        raise ValueError("--stages requires --continuous decoding")
    if guidance or gibbs_guidance:
        notes.append(f"prompt guidance: decoding w={guidance}, sweeps w={gibbs_guidance} (unconditional input = the first "
                     f"{prefix_len} positions masked; each guided forward counts as two)")
    gibbs_stats = None
    if int(getattr(args, "ban_eos_before", 0) or 0) > 0:
        eos_ids = [int(t) for t in str(args.eos_ids).split(",") if t.strip()]
        lo, hi = int(prefix_len), int(prefix_len) + int(args.ban_eos_before)
        base_forward = forward

        def forward(x, t, _f=base_forward):                 # noqa: F811 -- the decoders below call this one
            out = _f(x, t)
            lp, aux = (out if isinstance(out, tuple) else (out, None))
            band = lp[:, lo:hi].float()
            m = (x[:, lo:hi] == handle.mask_index)
            band[..., eos_ids] = torch.where(m[..., None], torch.full_like(band[..., eos_ids], float("-inf")),
                                             band[..., eos_ids])
            band = torch.where(m[..., None], torch.log_softmax(band, dim=-1), band)
            lp = lp.clone()
            lp[:, lo:hi] = band.to(lp.dtype)
            return (lp, aux) if isinstance(out, tuple) else lp
        notes.append(f"end-of-text {eos_ids} banned in generated positions 0..{int(args.ban_eos_before) - 1}")
    tracer = None
    if getattr(args, "trace_out", ""):
        if not args.continuous or args.gold:
            raise ValueError("--trace-out requires --continuous decoding")
        from mamba2pd.step_trace import StepTrace
        tracer = StepTrace(range(min(int(args.trace_rows), n_rows)), prefix_len)

    def save_commit(slots, steps, commit, last):
        step_list = steps.tolist()
        last_list = last.tolist()
        positions = [row.nonzero(as_tuple=True)[0].tolist() for row in commit.cpu()]
        selected_order = getattr(builder.policy, "last_order", None)
        selected_costs = getattr(builder.policy, "last_incremental_costs", None)
        for row_i, (slot, step_i, pos_i, forced_i) in enumerate(zip(slots, step_list, positions, last_list)):
            if len(commit_order[slot]) != step_i:
                raise RuntimeError(f"commit history for sample {slot} is out of order")
            entry = {"positions": pos_i, "budget_forced": bool(forced_i)}
            if selected_order is not None and sorted(selected_order[row_i]) == pos_i:
                entry["selection_order"] = selected_order[row_i]
                entry["incremental_costs"] = selected_costs[row_i]
                entry["total_predicted_pair_cost"] = float(sum(selected_costs[row_i]))
            commit_order[slot].append(entry)
    if args.gold:
        if rec is not None or prompts is None:
            raise ValueError("--gold needs --prompts (rows with a bin: source) and no --record-dir")
        tokens_gold = _gold_blocks(args.prompts, prompts, L, prefix_len)
        all_tokens.append(tokens_gold)
        nfe_rows.append(torch.zeros(tokens_gold.shape[0], dtype=torch.long))
        nfes.append(0)
        notes.append("gold: the prompts' real continuations from their source blocks, no decoding")
        log(f"gold: {tokens_gold.shape[0]} blocks of {L} tokens from the prompt file's bin: source")
    elif getattr(args, "remdm", "off") != "off":
        if prompts is None:
            raise ValueError("--remdm needs --prompts")
        init = initial_state(handle, prompts, range(n_rows), L)
        res = sample_remdm(forward, init.x, mask_index=handle.mask_index, steps=int(args.budget), batch_size=bs,
                           device=device, strategy=args.remdm, eta=float(args.remdm_eta), t_on=float(args.remdm_ton),
                           t_off=float(args.remdm_toff), alpha_on=float(args.remdm_alpha_on), generator=generator,
                           remask_by=args.remdm_by)
        gibbs_stats = res.gibbs_stats
        all_tokens.append(res.tokens.cpu())
        nfe_rows.append(res.nfe_per_row.cpu())
        passes_per_row = res.passes_per_row.cpu()
        nfes.append(res.nfe)
        notes.append(f"ReMDM-{args.remdm} eta {args.remdm_eta}: {res.nfe} batch forwards, {gibbs_stats['remasked']} remasks")
        log(f"remdm: batch forwards={res.nfe} remasked={gibbs_stats['remasked']}")
    elif args.continuous:
        if rec is not None or builder.policy is None:
            raise ValueError("--continuous is the benchmark path: no --record-dir and no oracle policy")
        init = initial_state(handle, prompts, range(n_rows), L)
        res = sample_continuous(forward, builder.policy, init.x, mask_index=handle.mask_index, budget=int(args.budget),
                                batch_size=bs, device=device, generator=generator,
                                on_commit=save_commit if commit_order is not None else None,
                                seq_within=bool(getattr(args, "seq_within_pass", False)),
                                gibbs_passes=int(getattr(args, "gibbs_passes", 0) or 0),
                                gibbs_rep_guard=int(getattr(args, "gibbs_rep_guard", 0) or 0),
                                gibbs_accept=_accept_factory(getattr(args, "gibbs_accept_policy", "")),
                                gibbs_sweeps=int(getattr(args, "gibbs_sweeps", 1) or 1),
                                gibbs_temperature=getattr(args, "gibbs_temperature", None),
                                gibbs_top_p=getattr(args, "gibbs_top_p", None),
                                gibbs_groups=getattr(args, "gibbs_groups", "stride"),
                                gibbs_group_model=(InterferenceBudget.from_probe(args.gibbs_group_model, args.gibbs_group_key)
                                                   if getattr(args, "gibbs_groups", "stride") == "adaptive" else None),
                                guidance=guidance, gibbs_guidance=gibbs_guidance, guidance_prompt_len=prefix_len,
                                stages=int(getattr(args, "stages", 1) or 1), tracer=tracer,
                                span_rounds=int(getattr(args, "span_rounds", 0) or 0), span_len=int(args.span_len),
                                span_count=int(args.span_count), span_passes=int(args.span_passes),
                                span_score_passes=int(args.span_score_passes), span_guidance=float(args.span_guidance),
                                span_score=args.span_score)
        gibbs_stats = res.gibbs_stats
        if tracer is not None:
            tracer.dump(args.trace_out, res.tokens.cpu(),
                        prompt_ids=[(i % len(prompts)) if prompts is not None else None for i in range(n_rows)],
                        nfe=res.nfe_per_row.cpu().tolist(), meta={"policy": builder.name, "budget": int(args.budget)})
            log(f"step trace of {len(tracer.rows)} rows -> {args.trace_out}")
        if gibbs_stats is not None:
            log(f"gibbs sweep: {gibbs_stats}")
        all_tokens.append(res.tokens.cpu())
        nfe_rows.append(res.nfe_per_row.cpu())
        passes_per_row = res.passes_per_row.cpu() if res.passes_per_row is not None else res.nfe_per_row.cpu()
        nfes.append(res.nfe)
        notes.append(f"continuous batching: {res.nfe} batch forwards for {n_rows} rows at batch size {bs}")
        log(f"continuous: batch forwards={res.nfe} mean nfe/row={float(res.nfe_per_row.float().mean()):.1f}")
    for b, rows in enumerate([] if (args.continuous or args.gold or getattr(args, "remdm", "off") != "off") else batches):
        init = initial_state(handle, prompts, rows, L)
        policy = builder.for_batch(init, expert_forward)
        if rec is not None:
            rec.bind_rows(list(rows))
        res: SampleResult = sample(forward, policy, mask_index=handle.mask_index, budget=int(args.budget), device=device,
                                   init=init, recorder=recorder, generator=generator)
        all_tokens.append(res.tokens.cpu())
        nfe_rows.append(res.nfe_per_row.cpu())
        nfes.append(res.nfe)
        if rec is not None and label_source == "expert_e8":
            _relabel_pending(rec, expert_forward, expert_p=int(args.expert_p), mask_index=handle.mask_index, device=device,
                             batch_size=relabel_bs, stats=relabel_stats)
        log(f"batch {b + 1}/{len(batches)}: nfe={res.nfe} commits/step={res.commits_per_step[:8]}..."
            + (f" files={rec.n_files}" if rec is not None else ""))
    sample_seconds = time.time() - t_s
    if isinstance(builder.policy, DependencyGate):
        notes.append(f"dependency gate {builder.policy.kind} {builder.policy.delta:g}: deferred {builder.policy.deferred_total} of "
                     f"{builder.policy.candidates_total} commit candidates, refilled {builder.policy.refilled_total}")
    if getattr(builder.policy, "rep_defer", 0):
        notes.append(f"rep_defer {builder.policy.rep_defer}: {builder.policy.deferred_total} position-passes flagged as "
                     f"repeating a committed n-gram and taken last")
    tokens = torch.cat(all_tokens, dim=0)
    nfe_per_row = torch.cat(nfe_rows, dim=0)
    if commit_order is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_commits)), exist_ok=True)
        with open(args.dump_commits, "w") as f:
            for i, steps_i in enumerate(commit_order):
                if len(steps_i) != int(passes_per_row[i]):
                    raise RuntimeError(f"sample {i} has {len(steps_i)} recorded passes, expected {int(passes_per_row[i])}")
                f.write(json.dumps({"id": i, "prompt_id": (i % len(prompts)) if prompts is not None else None,
                                    "nfe": len(steps_i), "steps": steps_i}) + "\n")

    # ---- scores -----------------------------------------------------------------------------------
    texts = handle.decode(tokens)
    n_distinct = len({tuple(row.tolist()) for row in tokens})
    if args.dump_samples:      # before any scoring, so a scorer failure never loses the decoded samples
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_samples)), exist_ok=True)
        with open(args.dump_samples, "w") as f:
            for i, s_ in enumerate(texts):
                f.write(json.dumps({"id": i, "prompt_id": (i % len(prompts)) if prompts is not None else None,
                                    "nfe": int(nfe_per_row[i]), "ids": tokens[i].tolist(), "text": s_}) + "\n")
    if getattr(args, "no_gen_ppl", False):
        gen_ppl_cont = gen_ppl = None
    else:
        gen_ppl_cont = float(handle.gen_ppl(handle.decode(tokens[:, prefix_len:]))) if prefix_len > 0 else None
        gen_ppl = float(handle.gen_ppl(texts))

    record_info = None
    if rec is not None:
        info = rec.stats()
        info.update({"policy": builder.name, "policy_config": builder.config, "budget": int(args.budget), "n_prompts": n_rows,
                     "prompt_ids": list(range(n_rows)), "prompt_source": args.prompts, "prefix_len": prefix_len,
                     "relabel": relabel_stats, "nfe_mean": float(nfe_per_row.float().mean())})
        _update_manifest(args.record_dir, member, info, spec, proj_path, proj_sha, handle, args)
        record_info = {"dir": os.path.abspath(args.record_dir), "member": member, "label_source": label_source,
                       "files": info["files"], "positions": info["positions"], "labelled": info["labelled"],
                       "positives": info["positives"], "pending": info["pending"], "feature_dim": spec.dim(),
                       "relabel_forwards": relabel_stats.get("nfe", 0)}

    gen_tokens = n_rows * (L - prefix_len)
    out = {
        "policy": builder.name,
        "policy_config": builder.config,
        "budget": int(args.budget),
        "length": L,
        "prefix_len": prefix_len,
        "prompts": os.path.abspath(args.prompts) if args.prompts else None,
        "n_samples": n_rows,
        "batch_size": bs,
        "experiment": handle.name,
        "seed": int(args.seed),
        "sampling": sampling_config(),
        "continuous": bool(args.continuous),
        "aux": use_aux,
        "nfe": max(nfes),
        "nfe_mean": round(float(nfe_per_row.float().mean()), 3),
        "nfe_median": float(nfe_per_row.float().median()),
        "nfe_max": int(nfe_per_row.max()),
        "forwards": sum(nfes),
        "gibbs": gibbs_stats,
        "stages": int(getattr(args, "stages", 1) or 1),
        "guidance": {"decode": float(getattr(args, "guidance", 0.0) or 0.0),
                     "sweep": float(getattr(args, "gibbs_guidance", 0.0) or 0.0)},
        "oracle_forwards": builder.oracle_forwards if builder.policy is None else None,
        **stats.summary(),
        "n_distinct": n_distinct,
        "record": record_info,
        "notes": notes,
        "sample_seconds": round(sample_seconds, 2),
        "gen_tokens_per_s": round(gen_tokens / max(sample_seconds, 1e-9), 1),
        "seconds": round(time.time() - t0, 1),
        "gen_ppl_cont": gen_ppl_cont,
        "gen_ppl": gen_ppl,
    }
    if builder.policy is not None and hasattr(builder.policy, "direct_stats"):
        out["direct_commit"] = builder.policy.direct_stats()
    if not args.json:
        log(texts[0][:500])
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
