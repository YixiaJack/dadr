"""Does the interference predictor predict interference? (advisor's feedback on the 10-31 report; plan in docs/11)

The rule (policy.InterferenceBudget) commits a set S of positions in one step from their marginals. Committing them one
at a time instead would draw each from its conditional on the ones before it. The error of the parallel step is
    T(S) = KL( P_seq(x_S) || Q_par(x_S) ) = sum_k E KL( p_{s_k}(. | x_{s_1..s_{k-1}}) || p_{s_k}(.) )
for a random order s_1..s_n of S: the TRUE set-level interference. For a pair it is D(i -> j) = E KL(p_j(. | x_i) || p_j),
the quantity order_probe.py measured and the predictor was fitted to; under pairwise additivity E_order T(S) is half the
sum of the measured pair interferences C_true(S) = sum_{i != j in S} D(i -> j), and the rule's predicted cost is
C_m(S) = sum_{i < j} I_m(i, j) for a coefficient set m. All distributions are softmax(logp / T) over the full vocabulary,
T = --temperature (the predictor's convention; order_probe.py).

For each --decoder (a "name|mamba2pd.eval policy args" spec, e.g. the tuned rule), the script decodes --n-prompts
development prompts, records every step (pre-commit state, commit set, entropies), picks --states-per-row steps per row
at random and measures on them:
  set mode   T(S) of the decoder's own commit sets (--paths random orders each);
  full mode  also T of control sets of the same size from the same state -- R: random positions, G: greedy minimum
             predicted interference under --greedy-model (the advisor's "deterministically pick the least-influencing
             positions") -- and the pairwise D(i -> j) inside S and R (sources subsampled to --max-src, --pair-draws
             draws each), plus unbiased pair records from R's sources to every masked target within --max-pair-dist.
Outputs (--out-dir): <decoder>.npz (raw records), <decoder>.json (summary), summary.json / summary.md over decoders:
  pair level   Spearman of each coefficient set's D-hat with the true D (pooled, within distance bins, within state);
               held-out R^2 of an affine recalibration log D ~ alpha + kappa log D-hat (kappa < 1: the predictor's
               spread is too wide); refits of the probe's functional forms on these states (the ceiling of each form);
  set level    Spearman of C_m(S) with T(S); within-state concordance of C_m and T over the sets S, R, G (does the
               predictor order the candidate sets of a step the way the truth does?); T(S) vs T(R) vs T(G); the
               higher-order factor T / (C_true / 2) (> 1: committing a third position disturbs more than the pairs say);
  where        T(S), |S|, T(S) / |S| and the decoder's own budget use by decoding progress;
  per sequence the estimated total true interference sum_t T(S_t) (steps x mean of the sampled steps);
  behaviour    (all steps) commits per step, entropy of the committed vs the masked positions, nearest same-step
               neighbour distance, the predicted cost by distance bin under the decoder's own and the probe's model.

    PY="scripts/bench/interference_validate.py --diffumamba-ckpt <final.pt> --prompts <dev jsonl> --prompt-offset 192 \\
        --n-prompts 48 --temperature 0.9 --top-p 0.9 --top-k 4096 --rank-noise 1e6 --measure full \\
        --score-models docs/results/order/explain_tuned/ablation_models.json \\
        --decoders-file scripts/bench/arms/validate_full.txt --out-dir <dir>" scripts/hpc/submit.sh scripts/hpc/pyjob.sbatch
(scripts/bench/interference_validate.sbatch wraps exactly this.)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import sys
import time

import numpy as np
import torch

from mamba2pd.common import add_model_args, add_sampling_args, apply_sampling_args, build_model, load_prompts
from mamba2pd.order_rl import prompt_states
from mamba2pd.policy import InterferenceBudget
from mamba2pd.sampler import State, sample

DIST_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 100000))
BIN_NAMES = ("1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+")
NN_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 100000))
NN_NAMES = ("1", "2", "3-4", "5-8", "9-16", "17+")
EPS = 1e-4


def log(m):
    print(m, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ small statistics
def _rank(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, r)
    return sums[inv] / cnt[inv]


def spearman(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = _rank(a[ok]), _rank(b[ok])
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def bin_index(dist):
    dist = np.asarray(dist)
    out = np.full(dist.shape, len(DIST_BINS) - 1, dtype=np.int64)
    for k, (lo, hi) in reversed(list(enumerate(DIST_BINS))):
        out[(dist >= lo) & (dist <= hi)] = k
    return out


def lstsq_r2(X_tr, y_tr, X_te, y_te):
    A_tr = np.concatenate([np.ones((len(X_tr), 1)), X_tr], 1)
    A_te = np.concatenate([np.ones((len(X_te), 1)), X_te], 1)
    coef, *_ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
    pred = A_te @ coef
    ss_tot = float(((y_te - y_te.mean()) ** 2).sum())
    return (1.0 - float(((y_te - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")), coef


def mean_se(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return {"mean": float("nan"), "se": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan"),
            "median": float(np.median(v)), "n": int(len(v))}


# ------------------------------------------------------------------------------------------------ coefficient sets
class PairModel:
    """log D-hat(i -> j) = c0 + w[bin |i - j|] + a log(H_i + eta) + b log(H_j + eta); I = D-hat(i -> j) + D-hat(j -> i)."""

    def __init__(self, name, coef, h_eps):
        self.name, self.coef, self.h_eps = name, [float(c) for c in coef], float(h_eps)

    def log_dhat(self, dist, H_i, H_j):
        c, w, a, b = self.coef[0], np.asarray(self.coef[1:9]), self.coef[9], self.coef[10]
        return c + w[bin_index(dist)] + a * np.log(np.asarray(H_i) + self.h_eps) + b * np.log(np.asarray(H_j) + self.h_eps)

    def pair_matrix(self, pos, H):
        """[n, n] I(i, j) with a zero diagonal (numpy)."""
        pos, H = np.asarray(pos), np.asarray(H, dtype=np.float64)
        dist = np.abs(pos[:, None] - pos[None, :])
        ld = self.log_dhat(np.maximum(dist, 1), H[:, None], H[None, :])
        I = np.exp(ld) + np.exp(ld).T
        np.fill_diagonal(I, 0.0)
        return I

    def set_cost(self, pos, H):
        return float(self.pair_matrix(pos, H).sum() / 2) if len(pos) > 1 else 0.0


def load_pair_models(paths, names):
    models = {}
    for path in paths:
        d = json.load(open(path))
        h_eps = float(d["pair_model_features"]["eps"])
        bins = [tuple(b) for b in d["pair_model_features"]["distance_bins"]]
        if tuple(bins) != DIST_BINS:
            raise ValueError(f"{path}: distance bins {bins} differ from {DIST_BINS}")
        for n, c in d["pair_model"].items():
            if names and n not in names:
                continue
            if len(c) != 11:
                raise ValueError(f"{path}: pair model {n} has {len(c)} coefficients, expected 11")
            models[n] = PairModel(n, c, h_eps)
    missing = [n for n in names if n not in models]
    if missing:
        raise ValueError(f"pair models {missing} not found in {paths}")
    return models


# ------------------------------------------------------------------------------------------------ decoders
def build_decoder(spec, handle, seed):
    """'name|mamba2pd.eval policy args' -> (name, policy, budget, config). ${VAR} are expanded from the environment."""
    from mamba2pd.eval import PolicyBuilder, build_parser
    name, _, rest = spec.partition("|")
    a = build_parser().parse_args(shlex.split(os.path.expandvars(rest)))
    pb = PolicyBuilder(a, handle.length, torch.Generator().manual_seed(seed), handle.device, handle.mask_index)
    if pb.policy is None:
        raise ValueError(f"decoder {name}: the oracle policy is not supported here")
    return name.strip(), pb.policy, int(a.budget), pb.config


def read_specs(args):
    specs = list(args.decoder or [])
    if args.decoders_file:
        for line in open(args.decoders_file):
            line = line.strip()
            if line and not line.startswith("#"):
                specs.append(line)
    if args.only:
        keep = set(args.only.split(","))
        specs = [s for s in specs if s.split("|", 1)[0].strip() in keep]
    if not specs:
        raise ValueError("no decoders (--decoder / --decoders-file / --only)")
    return specs


def tempered(lp_rows, T):
    return torch.log_softmax(lp_rows.float() / T, dim=-1)


def entropy_of(lp):
    return -(lp.exp() * lp).nan_to_num(0.0).sum(-1)


def unpack(out):
    return out[0] if isinstance(out, tuple) else out


class StepLog:
    """Sampler recorder: every step's pre-commit state, commit set and the entropies the rule sees."""

    def __init__(self, T, mask_index, n_mean=128, seed=0):
        self.T, self.mask_index, self.n_mean = T, mask_index, n_mean
        self.offset = 0
        self.steps: dict[int, list] = {}
        self.rng = np.random.default_rng(seed)

    def on_step(self, view):
        masked, commit = view.masked, view.commit & view.masked
        for b in range(masked.shape[0]):
            mpos = masked[b].nonzero(as_tuple=True)[0]
            if mpos.numel() == 0:
                continue
            S = commit[b].nonzero(as_tuple=True)[0]
            n_m = int(mpos.numel())
            pick = mpos[torch.as_tensor(self.rng.choice(n_m, size=min(self.n_mean, n_m), replace=False), device=mpos.device)]
            with torch.no_grad():
                H_S = entropy_of(tempered(view.logp[b, S], self.T)) if S.numel() else torch.zeros(0)
                H_m = entropy_of(tempered(view.logp[b, pick], self.T))
            self.steps.setdefault(self.offset + b, []).append({
                "step": int(view.step), "x": view.x[b].to("cpu", torch.int32).clone(), "S": S.cpu().numpy().astype(np.int32),
                "H_S": H_S.float().cpu().numpy(), "H_masked_mean": float(H_m.mean()), "n_masked": n_m,
                "forced_dump": not bool(view.policy_ran)})

    def on_end(self, tokens, nfe):
        pass


def decode_logged(forward, policy, x0, mask_index, budget, device, bs, steplog):
    toks, steps = [], []
    for s0 in range(0, x0.shape[0], bs):
        steplog.offset = s0
        xb = x0[s0 : s0 + bs].to(device)
        res = sample(forward, policy, mask_index=mask_index, budget=budget, device=device,
                     init=State(x=xb, step=0, budget=budget), recorder=steplog)
        toks.append(res.tokens.cpu())
        steps.append(res.nfe_per_row.cpu())
    return torch.cat(toks), torch.cat(steps)


# ------------------------------------------------------------------------------------------------ measurement
class Batched:
    """Run forwards on a list of [L] states in sub-batches; returns the tempered log-probs at requested positions."""

    def __init__(self, forward, mask_index, T, bs, device):
        self.forward, self.mask_index, self.T, self.bs, self.device = forward, mask_index, T, bs, device
        self.calls = 0

    def __call__(self, xs, positions):
        out = []
        for s0 in range(0, len(xs), self.bs):
            xb = torch.stack(xs[s0 : s0 + self.bs]).to(self.device)
            t = (xb == self.mask_index).float().mean(1, keepdim=True)
            with torch.no_grad():
                lp = unpack(self.forward(xb, t))
            self.calls += 1
            for r in range(xb.shape[0]):
                out.append(tempered(lp[r, positions[s0 + r]], self.T))
        return out


def greedy_min_set(pm, mpos, H, k, first):
    """The size-k set of masked positions with the least predicted interference, greedily from `first`."""
    I = pm.pair_matrix(mpos, H)
    chosen = [int(first)]
    acc = I[first].copy()
    acc[first] = np.inf
    for _ in range(k - 1):
        j = int(np.argmin(acc))
        if not np.isfinite(acc[j]):
            break
        chosen.append(j)
        acc = acc + I[j]
        acc[chosen] = np.inf
    return np.asarray(chosen)


def measure_chunk(states, run, args, models, gen, torch_gen, own_model):
    """states: dicts with x [L] (cpu), S (positions), progress, ...; adds the measurements in place."""
    dev = run.device
    T = run.T
    mask_index = run.mask_index
    want_sets = [s for s in args.sets.split(",") if s]
    want_pairs = [s for s in args.pairs.split(",") if s] if args.measure == "full" else []
    # 1. the state's own distributions at every masked position
    mposs = [(st["x"] == mask_index).nonzero(as_tuple=True)[0] for st in states]
    lp0s = run([st["x"] for st in states], [m.to(dev) for m in mposs])
    for st, mpos, lp0 in zip(states, mposs, lp0s):
        st["mpos"] = mpos.numpy()
        st["lp0"] = lp0
        st["H0"] = entropy_of(lp0).cpu().numpy()
        col = np.full(st["x"].numel(), -1, dtype=np.int64)
        col[st["mpos"]] = np.arange(len(st["mpos"]))
        st["col"] = col
        n = len(st["S"])
        sets = {"S": np.asarray(st["S"], dtype=np.int64)}
        if "R" in want_sets or "R" in want_pairs:
            sets["R"] = np.sort(gen.choice(st["mpos"], size=n, replace=False))
        if "G" in want_sets:
            first = int(gen.integers(len(st["mpos"])))
            sets["G"] = np.sort(st["mpos"][greedy_min_set(models[args.greedy_model], st["mpos"], st["H0"], n, first)])
        st["sets"] = sets
        st["T"] = {}
        st["T_paths"] = {}
        st["C"] = {z: {m: pm.set_cost(Z, st["H0"][col[Z]]) for m, pm in models.items()} for z, Z in sets.items()}
        if own_model is not None:
            st["C_own"] = {z: own_model.set_cost(Z, st["H0"][col[Z]]) for z, Z in sets.items()}
        st["H_set"] = {z: float(st["H0"][col[Z]].mean()) for z, Z in sets.items()}
    # 2. sequential paths: T(Z) for every requested set with |Z| >= 2
    paths = []
    for si, st in enumerate(states):
        for z in want_sets:
            Z = st["sets"].get(z)
            if Z is None or len(Z) < 2:
                if Z is not None:
                    st["T"][z] = 0.0
                    st["T_paths"][z] = [0.0]
                continue
            for p in range(args.paths):
                order = gen.permutation(Z)
                x = st["x"].clone()
                i0 = int(order[0])
                tok = torch.multinomial(st["lp0"][st["col"][i0]].exp(), 1, generator=torch_gen).item()
                x[i0] = tok
                paths.append({"si": si, "z": z, "order": order, "k": 1, "x": x, "kl": []})
    active = paths
    while active:
        lps = run([pth["x"] for pth in active], [torch.as_tensor([int(pth["order"][pth["k"]])], device=dev) for pth in active])
        nxt = []
        for pth, lp in zip(active, lps):
            st = states[pth["si"]]
            j = int(pth["order"][pth["k"]])
            lp_ref = st["lp0"][st["col"][j]]
            pth["kl"].append(float((lp[0].exp() * (lp[0] - lp_ref)).nan_to_num(0.0).sum()))
            pth["x"][j] = torch.multinomial(lp[0].exp(), 1, generator=torch_gen).item()
            pth["k"] += 1
            if pth["k"] < len(pth["order"]):
                nxt.append(pth)
        active = nxt
    for pth in paths:
        st = states[pth["si"]]
        st["T_paths"].setdefault(pth["z"], []).append(float(sum(pth["kl"])))
    for st in states:
        for z, v in st["T_paths"].items():
            st["T"][z] = float(np.mean(v))
    # 3. pairwise D inside the sets, and unbiased pair records from R's sources
    if want_pairs:
        jobs = []
        for si, st in enumerate(states):
            for z in want_pairs:
                Z = st["sets"][z]
                src = Z if len(Z) <= args.max_src else gen.choice(Z, size=args.max_src, replace=False)
                st.setdefault("pair_src", {})[z] = np.asarray(src)
                for i in src:
                    for _ in range(args.pair_draws):
                        x = st["x"].clone()
                        i = int(i)
                        x[i] = torch.multinomial(st["lp0"][st["col"][i]].exp(), 1, generator=torch_gen).item()
                        jobs.append((si, z, i, x))
        D_acc: dict = {}
        mposs_dev = [torch.as_tensor(st["mpos"], device=dev) for st in states]
        for s0 in range(0, len(jobs), run.bs):
            sub = jobs[s0 : s0 + run.bs]
            lps = run([j[3] for j in sub], [mposs_dev[j[0]] for j in sub])
            for (si, z, i, _), lp in zip(sub, lps):
                kl = (lp.exp() * (lp - states[si]["lp0"])).nan_to_num(0.0).sum(-1).cpu().numpy()
                key = (si, z, i)
                D_acc[key] = D_acc.get(key, 0.0) + kl / args.pair_draws
        for si, st in enumerate(states):
            col, mpos = st["col"], st["mpos"]
            committed = (st["x"] != mask_index).numpy().astype(np.int64)
            ccum = np.concatenate([[0], committed.cumsum()])
            st["C_true"], st["pairs"] = {}, []
            for z in want_pairs:
                Z = st["sets"][z]
                src = st["pair_src"][z]
                tot = 0.0
                for i in src:
                    D = D_acc[(si, z, int(i))]
                    others = Z[Z != i]
                    tot += float(D[col[others]].sum())
                    if z == "R" or args.pair_records_all:
                        js = mpos[(mpos != i) & (np.abs(mpos - i) <= args.max_pair_dist)]
                    else:
                        js = others
                    lo, hi = np.minimum(js, i), np.maximum(js, i)
                    st["pairs"].append({"set": z, "src": np.full(len(js), int(i)), "dst": js, "dist": np.abs(js - int(i)),
                                        "D": D[col[js]], "H_i": np.full(len(js), st["H0"][col[int(i)]]), "H_j": st["H0"][col[js]],
                                        "n_between": ccum[hi] - ccum[lo + 1], "in_set": np.isin(js, Z)})
                st["C_true"][z] = tot * len(Z) / max(len(src), 1)
    # 4. chain terms against the pairwise-additive prediction (the advisor's 11-02 point: a third position may be moved by
    #    two others together). Term t of a path is KL(p_{s_t}(. | x_{s_0..s_{t-1}}) || p_{s_t}); if the effects of the
    #    earlier commits add up, its expectation is sum_{m<t} D(s_m -> s_t). For t = 1 the two are equal by definition (a
    #    check of the estimator); a ratio away from 1 at t >= 2 is the higher-order effect. Needs every member of the set
    #    as a pair source (--max-src >= the set size).
    if want_pairs:
        for pid, pth in enumerate(paths):
            si, z = pth["si"], pth["z"]
            st = states[si]
            if z not in want_pairs or len(st["pair_src"][z]) < len(st["sets"][z]):
                continue
            order, col = pth["order"].astype(np.int64), st["col"]
            rec = st.setdefault("terms", [])
            for t, kl in enumerate(pth["kl"]):
                j = int(order[t + 1])
                prev = order[: t + 1]
                pred = float(sum(D_acc[(si, z, int(i))][col[j]] for i in prev))
                d = np.abs(prev - j)
                near = d <= 8
                sandwich = bool((prev[near] < j).any() and (prev[near] > j).any())
                rec.append((z, pid, t + 1, float(kl), pred, int(d.min()), int(near.sum()), sandwich,
                            float(st["H0"][col[j]]), len(order)))
    for st in states:          # free the big tensors
        del st["lp0"]


# ------------------------------------------------------------------------------------------------ summaries
def pair_summary(P, models, test_frac=0.3, seed=0):
    """P: concatenated pair records. Pooled / within-bin / within-state Spearman, recalibrated R^2, form refits."""
    out = {"n_pairs": int(len(P["D"])), "n_states": int(len(np.unique(P["state"]))), "models": {}, "refits": {}}
    if len(P["D"]) < 50:
        return out
    y = np.log(P["D"] + EPS)
    states = np.unique(P["state"])
    rs = np.random.default_rng(seed)
    te_states = set(rs.choice(states, size=max(1, int(len(states) * test_frac)), replace=False).tolist())
    te = np.isin(P["state"], list(te_states))
    bins = bin_index(P["dist"])
    for name, pm in models.items():
        ld = pm.log_dhat(P["dist"], P["H_i"], P["H_j"])
        within = {}
        for k, bn in enumerate(BIN_NAMES):
            m = bins == k
            if m.sum() >= 30:
                within[bn] = spearman(ld[m], P["D"][m])
        wts = [int((bins == k).sum()) for k, bn in enumerate(BIN_NAMES) if bn in within]
        per_state = []
        for s in states:
            m = P["state"] == s
            if m.sum() >= 20:
                per_state.append(spearman(ld[m], P["D"][m]))
        r2, coef = lstsq_r2(ld[~te][:, None], y[~te], ld[te][:, None], y[te])
        # decile calibration of the recalibrated prediction
        pred = coef[0] + coef[1] * ld
        q = np.quantile(pred[te], np.linspace(0, 1, 11))
        calib = []
        for a, b in zip(q[:-1], q[1:]):
            m = te & (pred >= a) & (pred <= b)
            if m.sum():
                calib.append({"pred_log_D": float(pred[m].mean()), "true_log_D": float(y[m].mean()), "n": int(m.sum())})
        out["models"][name] = {
            "spearman": spearman(ld, P["D"]),
            "spearman_within_bin": within,
            "spearman_within_bin_weighted": float(np.average([within[b] for b in within], weights=wts)) if within else float("nan"),
            "spearman_within_state_mean": float(np.nanmean(per_state)) if per_state else float("nan"),
            "pearson_log": float(np.corrcoef(ld, y)[0, 1]),
            "heldout_r2_recalibrated": r2, "recal_kappa": float(coef[1]), "recal_alpha": float(coef[0]),
            "calibration_deciles": calib}
    lHi, lHj = np.log(P["H_i"] + EPS), np.log(P["H_j"] + EPS)
    onehot = np.stack([bins == k for k in range(len(BIN_NAMES))], 1).astype(np.float64)
    forms = {"distance": onehot[:, 1:], "entropies": np.stack([lHi, lHj], 1),
             "distance+entropies": np.concatenate([onehot[:, 1:], np.stack([lHi, lHj], 1)], 1),
             "distance+entropies+between": np.concatenate([onehot[:, 1:], np.stack([lHi, lHj, np.log1p(P["n_between"])], 1)], 1)}
    for name, X in forms.items():
        r2, coef = lstsq_r2(X[~te], y[~te], X[te], y[te])
        out["refits"][name] = {"heldout_r2": r2, "coef": [float(c) for c in coef]}
    return out


def set_summary(rows, models, sets, own_eps):
    out = {"n_states": len(rows)}
    if not rows:
        return out
    has = lambda r, z: z in r["T"]  # noqa: E731
    S2 = [r for r in rows if len(r["sets"]["S"]) >= 2]
    T_S = np.array([r["T"]["S"] for r in S2])
    sizeS = np.array([len(r["sets"]["S"]) for r in S2])
    npairs = sizeS * (sizeS - 1) / 2
    out["spearman_C_vs_T"] = {m: spearman([r["C"]["S"][m] for r in S2], T_S) for m in models}
    out["spearman_C_vs_T_per_pair"] = {m: spearman(np.array([r["C"]["S"][m] for r in S2]) / npairs, T_S / npairs) for m in models}
    out["T_per_commit"] = {z: mean_se([r["T"][z] / max(len(r["sets"][z]), 1) for r in rows if has(r, z)]) for z in sets}
    out["T"] = {z: mean_se([r["T"][z] for r in rows if has(r, z)]) for z in sets}
    out["mean_entropy_of_set"] = {z: mean_se([r["H_set"][z] for r in rows if z in r["H_set"]]) for z in sets}
    for z in ("R", "G"):
        both = [r for r in S2 if has(r, z)]
        if both:
            ratio = [r["T"]["S"] / r["T"][z] for r in both if r["T"][z] > 0]
            out[f"S_vs_{z}"] = {"share_T_S_lower": float(np.mean([r["T"]["S"] < r["T"][z] for r in both])),
                                "median_ratio_T_S_over": float(np.median(ratio)) if ratio else float("nan"), "n": len(both)}
    # within-state concordance of predicted and true ordering over the set types
    conc = {}
    for m in models:
        agree, tot = 0, 0
        for r in S2:
            zs = [z for z in sets if has(r, z) and len(r["sets"][z]) >= 2]
            for a in range(len(zs)):
                for b in range(a + 1, len(zs)):
                    dt = r["T"][zs[a]] - r["T"][zs[b]]
                    dc = r["C"][zs[a]][m] - r["C"][zs[b]][m]
                    if dt != 0 and dc != 0:
                        agree += int((dt > 0) == (dc > 0))
                        tot += 1
        conc[m] = {"concordance": agree / tot if tot else float("nan"), "n_comparisons": tot}
    out["within_state_concordance"] = conc
    if any("C_true" in r for r in rows):
        ho = {}
        for z in sets:
            v = [r["T"][z] / (r["C_true"][z] / 2) for r in rows if "C_true" in r and z in r["C_true"] and r["C_true"][z] > 0
                 and has(r, z) and len(r["sets"][z]) >= 3]
            if v:
                ho[z] = {"median": float(np.median(v)), "mean": float(np.mean(v)), "n": len(v)}
        out["higher_order_factor_T_over_half_Ctrue"] = ho
        out["spearman_Ctrue_vs_T"] = spearman([r["C_true"]["S"] for r in S2 if "S" in r.get("C_true", {})],
                                              [r["T"]["S"] for r in S2 if "S" in r.get("C_true", {})])
    # by progress
    prog = np.array([r["progress"] for r in rows])
    edges = np.linspace(0, 1, 6)
    by = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = [r for r, p in zip(rows, prog) if a <= p < b or (b == 1 and p == 1)]
        if not sel:
            continue
        e = {"progress": f"{a:.1f}-{b:.1f}", "n": len(sel), "size_S": float(np.mean([len(r["sets"]["S"]) for r in sel])),
             "T_S": float(np.mean([r["T"]["S"] for r in sel])),
             "T_S_per_commit": float(np.mean([r["T"]["S"] / max(len(r["sets"]["S"]), 1) for r in sel]))}
        if own_eps and all("C_own" in r for r in sel):
            e["own_budget_used"] = float(np.mean([r["C_own"]["S"] / own_eps for r in sel]))
        by.append(e)
    out["by_progress"] = by
    return out


def behaviour_summary(steps_by_row, own_model, probe_model, gen_len):
    sizes, h_c, h_m, nn, prog_rows = [], [], [], np.zeros(len(NN_BINS)), []
    share_own, share_probe = np.zeros(len(DIST_BINS)), np.zeros(len(DIST_BINS))
    for steps in steps_by_row.values():
        for s in steps:
            S, H_S = s["S"], s["H_S"]
            sizes.append(len(S))
            prog_rows.append((1 - s["n_masked"] / gen_len, len(S)))
            if len(S):
                h_c.append(float(np.mean(H_S)))
                h_m.append(s["H_masked_mean"])
            if len(S) >= 2:
                srt = np.sort(S)
                gaps = np.diff(srt)
                near = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
                for k, (lo, hi) in enumerate(NN_BINS):
                    nn[k] += ((near >= lo) & (near <= hi)).sum()
                bi = bin_index(np.abs(S[:, None] - S[None, :]))
                iu = np.triu_indices(len(S), 1)
                for pm, acc in ((own_model, share_own), (probe_model, share_probe)):
                    if pm is None:
                        continue
                    I = pm.pair_matrix(S, H_S)
                    np.add.at(acc, bi[iu], I[iu])
    edges = np.linspace(0, 1, 6)
    pr = np.array(prog_rows) if prog_rows else np.zeros((0, 2))
    by = [{"progress": f"{a:.1f}-{b:.1f}", "commits_per_step": float(pr[(pr[:, 0] >= a) & (pr[:, 0] < b + (b == 1)), 1].mean())}
          for a, b in zip(edges[:-1], edges[1:]) if ((pr[:, 0] >= a) & (pr[:, 0] < b + (b == 1))).any()]
    out = {"steps_per_row": mean_se([len(v) for v in steps_by_row.values()]),
           "commits_per_step": mean_se(sizes), "commits_by_progress": by,
           "entropy_committed": mean_se(h_c), "entropy_masked": mean_se(h_m),
           "nearest_same_step_neighbour_share": {n: float(v / nn.sum()) if nn.sum() else float("nan") for n, v in zip(NN_NAMES, nn)}}
    if own_model is not None and share_own.sum() > 0:
        out["own_predicted_cost_share_by_distance"] = {n: float(v / share_own.sum()) for n, v in zip(BIN_NAMES, share_own)}
    if probe_model is not None and share_probe.sum() > 0:
        out["probe_predicted_cost_share_by_distance"] = {n: float(v / share_probe.sum()) for n, v in zip(BIN_NAMES, share_probe)}
    return out


TERM_COLS = ("state", "row", "progress", "set", "path", "n_prev", "measured", "predicted", "min_dist_prev",
             "n_prev_within8", "sandwich8", "H", "size")
NPREV_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 6))
MIND_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 64), (65, 10 ** 6))
SIZE_BINS = ((2, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 6))


def _bname(lo, hi):
    return f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10 ** 6 else f"{lo}-{hi}")


def boot_ratio(num, den, groups, reps=2000, seed=0):
    """Ratio of sums sum(num) / sum(den) with a cluster bootstrap over `groups` (the measured states): [ratio, lo, hi]."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    if len(num) == 0 or den.sum() <= 0:
        return [float("nan")] * 3
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(ug))
    sd = np.bincount(inv, weights=den, minlength=len(ug))
    idx = np.random.default_rng(seed).integers(0, len(ug), size=(reps, len(ug)))
    r = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-300)
    return [float(sn.sum() / sd.sum()), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]


def higher_order_summary(Tz, rows, sets):
    """Measured chain terms against the pairwise-additive prediction, by number of earlier commits, by the distance to the
    nearest earlier commit and for sandwiched positions; and the set-level factor sum T / sum (C_true / 2) by set size."""
    out = {"terms": {}, "set_level": {}}
    for z in sorted(set(Tz["set"].tolist())):
        m = Tz["set"] == z
        meas, pred, st, npv = Tz["measured"][m], Tz["predicted"][m], Tz["state"][m], Tz["n_prev"][m]
        e = {"n_terms": int(m.sum()), "by_n_prev": [], "n_prev_ge2_by_min_dist": [], "n_prev_ge2_sandwich8": {}}
        for lo, hi in NPREV_BINS:
            s = (npv >= lo) & (npv <= hi)
            if s.sum():
                e["by_n_prev"].append({"n_prev": _bname(lo, hi), "n": int(s.sum()), "mean_measured": float(meas[s].mean()),
                                       "mean_predicted": float(pred[s].mean()), "ratio": boot_ratio(meas[s], pred[s], st[s])})
        g2 = npv >= 2
        e["n_prev_ge2"] = {"n": int(g2.sum()), "ratio": boot_ratio(meas[g2], pred[g2], st[g2])}
        md = Tz["min_dist_prev"][m]
        for lo, hi in MIND_BINS:
            s = g2 & (md >= lo) & (md <= hi)
            if s.sum():
                e["n_prev_ge2_by_min_dist"].append({"min_dist": _bname(lo, hi), "n": int(s.sum()), "mean_measured": float(meas[s].mean()),
                                                    "ratio": boot_ratio(meas[s], pred[s], st[s])})
        sw = Tz["sandwich8"][m].astype(bool)
        for key, s in (("sandwiched", g2 & sw), ("not_sandwiched", g2 & ~sw)):
            if s.sum():
                e["n_prev_ge2_sandwich8"][key] = {"n": int(s.sum()), "mean_measured": float(meas[s].mean()),
                                                  "ratio": boot_ratio(meas[s], pred[s], st[s])}
        out["terms"][z] = e
    for z in sets:
        rs = [(i, r) for i, r in enumerate(rows) if z in r.get("C_true", {}) and z in r["T"] and len(r["sets"][z]) >= 2]
        if not rs:
            continue
        T = np.array([r["T"][z] for _, r in rs])
        half = np.array([r["C_true"][z] / 2 for _, r in rs])
        size = np.array([len(r["sets"][z]) for _, r in rs])
        gi = np.array([i for i, _ in rs])
        e = {"n_sets": len(rs), "mean_T": float(T.mean()), "mean_half_Ctrue": float(half.mean()),
             "ratio_all": boot_ratio(T, half, gi), "by_size": []}
        for lo, hi in SIZE_BINS:
            s = (size >= lo) & (size <= hi)
            if s.sum():
                e["by_size"].append({"size": _bname(lo, hi), "n": int(s.sum()), "mean_T": float(T[s].mean()),
                                     "ratio": boot_ratio(T[s], half[s], gi[s])})
        out["set_level"][z] = e
    return out


def write_markdown(path, summary):
    md = ["# Interference predictor validation", ""]
    dec = summary["decoders"]
    md += ["## Per decoder", "", "| decoder | steps / row | commits / step | T(S) per step | T(S) per commit | est. total T per sequence | T(S) < T(R) | T(S) < T(G) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, d in dec.items():
        s = d["sets"]
        tot = d["total_T_per_sequence"]
        md.append(f"| {n} | {d['behaviour']['steps_per_row']['mean']:.1f} | {d['behaviour']['commits_per_step']['mean']:.1f} | "
                  f"{s['T']['S']['mean']:.3f} | {s['T_per_commit']['S']['mean']:.4f} | {tot['mean']:.2f} ± {tot['se']:.2f} | "
                  f"{s.get('S_vs_R', {}).get('share_T_S_lower', float('nan')):.2f} | {s.get('S_vs_G', {}).get('share_T_S_lower', float('nan')):.2f} |")
    for n, d in dec.items():
        md += ["", f"## {n}", ""]
        s = d["sets"]
        md += ["Set level (the decoder's own sets S): Spearman of the predicted cost with the true T(S), and within-state "
               "concordance of the predicted and true ordering of S / R / G:", "",
               "| coefficients | Spearman C vs T | per pair | within-state concordance |", "|---|---:|---:|---:|"]
        for m in s["spearman_C_vs_T"]:
            md.append(f"| {m} | {s['spearman_C_vs_T'][m]:+.3f} | {s['spearman_C_vs_T_per_pair'][m]:+.3f} | "
                      f"{s['within_state_concordance'][m]['concordance']:.3f} (n {s['within_state_concordance'][m]['n_comparisons']}) |")
        if "higher_order_factor_T_over_half_Ctrue" in s:
            md += ["", "Higher-order factor T / (C_true / 2) (1 = the pairs explain the set): "
                   + ", ".join(f"{z} median {v['median']:.2f}" for z, v in s["higher_order_factor_T_over_half_Ctrue"].items())
                   + f"; Spearman(C_true, T) {s.get('spearman_Ctrue_vs_T', float('nan')):+.3f}"]
        md += ["", "By progress: " + "; ".join(f"{e['progress']}: |S| {e['size_S']:.1f}, T {e['T_S']:.3f}, T/commit {e['T_S_per_commit']:.4f}"
                                              + (f", budget used {e['own_budget_used']:.2f}" if "own_budget_used" in e else "")
                                              for e in s["by_progress"])]
        if d.get("pairs") and d["pairs"].get("models"):
            p = d["pairs"]
            md += ["", f"Pair level ({p['n_pairs']} pairs from random sources, {p['n_states']} states):", "",
                   "| coefficients | Spearman | within distance bin | within state | recalibrated held-out R^2 | kappa |",
                   "|---|---:|---:|---:|---:|---:|"]
            for m, v in p["models"].items():
                md.append(f"| {m} | {v['spearman']:+.3f} | {v['spearman_within_bin_weighted']:+.3f} | {v['spearman_within_state_mean']:+.3f} | "
                          f"{v['heldout_r2_recalibrated']:.3f} | {v['recal_kappa']:.2f} |")
            md += ["", "Refits of the functional forms on these states (held-out R^2): "
                   + ", ".join(f"{k} {v['heldout_r2']:.3f}" for k, v in p["refits"].items())]
        ho = d.get("higher_order")
        if ho:
            fmt = lambda r: f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]"  # noqa: E731
            md += ["", "Higher order, set level: sum T / sum (C_true / 2) (1 = the pairs add up):", "",
                   "| set | sets | mean T | ratio | " + " | ".join(f"size {b[0]}" for b in [(_bname(*x),) for x in SIZE_BINS]) + " |",
                   "|---|---:|---:|---:|" + "---:|" * len(SIZE_BINS)]
            for z, e in ho["set_level"].items():
                cells = {b["size"]: f"{b['ratio'][0]:.2f} (n {b['n']})" for b in e["by_size"]}
                md.append(f"| {z} | {e['n_sets']} | {e['mean_T']:.4f} | {fmt(e['ratio_all'])} | "
                          + " | ".join(cells.get(_bname(*x), "") for x in SIZE_BINS) + " |")
            md += ["", "Higher order, chain terms: measured / pairwise-additive prediction by the number of earlier commits "
                   "(1 = check of the estimator):", ""]
            for z, e in ho["terms"].items():
                md.append(f"- {z}: " + "; ".join(f"{b['n_prev']} earlier: {fmt(b['ratio'])} (n {b['n']}, mean {b['mean_measured']:.4f})"
                                                 for b in e["by_n_prev"]))
                md.append(f"  - >= 2 earlier, by nearest earlier commit: " + "; ".join(
                    f"d {b['min_dist']}: {fmt(b['ratio'])} (n {b['n']})" for b in e["n_prev_ge2_by_min_dist"]))
                md.append("  - >= 2 earlier, sandwiched within 8: " + "; ".join(
                    f"{k}: {fmt(v['ratio'])} (n {v['n']}, mean {v['mean_measured']:.4f})" for k, v in e["n_prev_ge2_sandwich8"].items()))
        b = d["behaviour"]
        md += ["", f"Behaviour: entropy committed {b['entropy_committed']['mean']:.2f} vs masked {b['entropy_masked']['mean']:.2f}; "
               "nearest same-step neighbour " + ", ".join(f"{k}: {v:.2f}" for k, v in b["nearest_same_step_neighbour_share"].items())]
        for key in ("own_predicted_cost_share_by_distance", "probe_predicted_cost_share_by_distance"):
            if key in b:
                md.append(f"{key}: " + ", ".join(f"{k} {v:.2f}" for k, v in b[key].items()))
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")


# ------------------------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    add_sampling_args(p)
    p.add_argument("--prompts", default=None, help="DEVELOPMENT prompts (jsonl), disjoint from the evaluation set")
    p.add_argument("--prompt-offset", type=int, default=192,
                   help="skip this many prompts of the file (blackbox_tune used the first 128, calibrate_eps.py 128-191)")
    p.add_argument("--n-prompts", type=int, default=48)
    p.add_argument("--prefix-len", type=int, default=256)
    p.add_argument("--decoder", action="append", help="'name|mamba2pd.eval policy args' (repeatable)")
    p.add_argument("--decoders-file", default=None, help="file of decoder specs, one per line (# comments)")
    p.add_argument("--only", default="", help="comma-separated decoder names to keep")
    p.add_argument("--score-models", action="append", required=True,
                   help="JSON with pair_model / pair_model_features (explain_tuned.py's ablation_models.json); repeatable")
    p.add_argument("--score-names", default="probe,tuned_t25,tuned_t40,t25_step,t25_kernel,t25_nodist,t25_noent",
                   help="coefficient sets to score with (comma-separated; '' = every set in the files)")
    p.add_argument("--probe-name", default="probe", help="which score model is the hand rule's (for the behaviour shares)")
    p.add_argument("--greedy-model", default="tuned_t25", help="coefficients of the greedy control set G")
    p.add_argument("--measure", choices=("set", "full"), default="set")
    p.add_argument("--sets", default=None, help="set types to measure T for (default: S for set, S,R,G for full)")
    p.add_argument("--pairs", default="S,R", help="full mode: set types whose pairwise D is measured")
    p.add_argument("--pair-records-all", action="store_true", help="pair records to every masked target for S sources too")
    p.add_argument("--states-per-row", type=int, default=6)
    p.add_argument("--paths", type=int, default=2, help="random orders per set for T")
    p.add_argument("--pair-draws", type=int, default=2)
    p.add_argument("--max-src", type=int, default=16)
    p.add_argument("--max-pair-dist", type=int, default=128)
    p.add_argument("--chunk-states", type=int, default=8, help="states measured together (GPU memory: ~150 MB each)")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    args.sets = args.sets or ("S" if args.measure == "set" else "S,R,G")
    sets = [s for s in args.sets.split(",") if s]
    apply_sampling_args(args)
    T = args.temperature if args.temperature > 0 else 1.0
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    names = [n for n in args.score_names.split(",") if n]
    models = load_pair_models(args.score_models, names)
    if "G" in sets and args.greedy_model not in models:
        raise ValueError(f"--greedy-model {args.greedy_model} is not among the score models")
    handle = build_model(args, want_aux=False)
    forward = handle.forward_plain
    if handle.fake is not None:
        from mamba2pd.expert import rowwise_forward
        forward = rowwise_forward(forward)
    L = handle.length
    prefix = int(args.prefix_len) if args.prompts else 0
    gen_len = max(L - prefix, 1)
    if args.prompts:
        prompts = load_prompts(args.prompts, handle, prefix, args.prompt_offset + args.n_prompts)[args.prompt_offset:]
        if len(prompts) < args.n_prompts:
            raise ValueError(f"only {len(prompts)} prompts after offset {args.prompt_offset}")
    else:
        prompts = [[] for _ in range(args.n_prompts)]
    x0 = prompt_states(prompts, L, handle.mask_index)
    bs = max(1, int(args.batch_size))
    run = Batched(forward, handle.mask_index, T, bs, handle.device)
    summary = {"args": {k: v for k, v in vars(args).items()}, "temperature": T, "decoders": {}}
    for spec in read_specs(args):
        name, policy, budget, cfg = build_decoder(spec, handle, args.seed)
        own = PairModel("own", policy.coef, policy.h_eps) if isinstance(policy, InterferenceBudget) else None
        own_eps = float(policy.eps) if isinstance(policy, InterferenceBudget) else None
        log(f"=== {name}: {cfg} | budget {budget}")
        t0 = time.time()
        steplog = StepLog(T, handle.mask_index, seed=args.seed)
        tokens, steps = decode_logged(forward, policy, x0, handle.mask_index, budget, handle.device, bs, steplog)
        log(f"  decoded {len(prompts)} rows in {time.time() - t0:.0f} s, mean steps {float(steps.double().mean()):.1f}")
        gen = np.random.default_rng(args.seed)
        torch_gen = torch.Generator(device=handle.device).manual_seed(args.seed)
        chosen = []
        for row, st_list in sorted(steplog.steps.items()):
            k = min(args.states_per_row, len(st_list))
            for idx in sorted(gen.choice(len(st_list), size=k, replace=False).tolist()):
                s = st_list[idx]
                chosen.append({"row": row, "step": s["step"], "n_steps_row": len(st_list), "x": s["x"].long(),
                               "S": s["S"].astype(np.int64), "progress": 1 - s["n_masked"] / gen_len,
                               "n_masked": s["n_masked"], "forced_dump": s["forced_dump"]})
        t1 = time.time()
        for c0 in range(0, len(chosen), args.chunk_states):
            measure_chunk(chosen[c0 : c0 + args.chunk_states], run, args, models, gen, torch_gen, own)
            if (c0 // args.chunk_states) % 10 == 0:
                log(f"  measured {min(c0 + args.chunk_states, len(chosen))}/{len(chosen)} states, {run.calls} batched forwards, "
                    f"{time.time() - t1:.0f} s")
        # per-row total: steps x mean sampled T(S)
        by_row: dict = {}
        for r in chosen:
            by_row.setdefault(r["row"], []).append(r)
        totals = [rs[0]["n_steps_row"] * float(np.mean([r["T"]["S"] for r in rs])) for rs in by_row.values()]
        # raw records first, so a failing summary never loses a measurement
        P = None
        recs = [dict(pr, state=np.full(len(pr["D"]), si), progress=np.full(len(pr["D"]), r["progress"]))
                for si, r in enumerate(chosen) for pr in r.get("pairs", []) if len(pr["D"])]   # a 1-element set has no pairs
        if recs:
            P = {k: np.concatenate([np.asarray(pr[k]) for pr in recs])
                 for k in ("state", "src", "dst", "dist", "D", "H_i", "H_j", "n_between", "in_set", "progress")}
            P["set"] = np.concatenate([np.full(len(pr["D"]), pr["set"]) for pr in recs])
            np.savez_compressed(os.path.join(args.out_dir, f"{name}_pairs.npz"), **P)
        t_rec = [(si, r["row"], r["progress"]) + tr for si, r in enumerate(chosen) for tr in r.get("terms", [])]
        Tz = None
        if t_rec:
            Tz = {c: np.asarray([t[k] for t in t_rec]) for k, c in enumerate(TERM_COLS)}
            np.savez_compressed(os.path.join(args.out_dir, f"{name}_terms.npz"), **Tz)
        rows_out = {"row": [r["row"] for r in chosen], "step": [r["step"] for r in chosen], "progress": [r["progress"] for r in chosen],
                    "size_S": [len(r["sets"]["S"]) for r in chosen]}
        for z in sets:
            rows_out[f"T_{z}"] = [r["T"].get(z, np.nan) for r in chosen]
            for m in models:
                rows_out[f"C_{z}_{m}"] = [r["C"].get(z, {}).get(m, np.nan) for r in chosen]
            rows_out[f"Ctrue_{z}"] = [r.get("C_true", {}).get(z, np.nan) for r in chosen]
        np.savez_compressed(os.path.join(args.out_dir, f"{name}_sets.npz"), **{k: np.asarray(v, dtype=np.float64) for k, v in rows_out.items()})

        def safe(label, fn):
            try:
                return fn()
            except Exception as exc:   # keep the other summaries; the raw npz files are already written
                log(f"  summary '{label}' failed: {type(exc).__name__}: {exc}")
                return {"error": f"{type(exc).__name__}: {exc}"}
        pairs = safe("pairs", lambda: pair_summary({k: v[P["set"] == "R"] for k, v in P.items()}, models)) if P is not None else {}
        higher = safe("higher_order", lambda: higher_order_summary(Tz, chosen, sets)) if Tz is not None else None
        res = {"spec": spec, "higher_order": higher, "policy_config": cfg, "budget": budget, "mean_steps": float(steps.double().mean()),
               "n_rows": len(prompts), "n_states_measured": len(chosen), "own_eps": own_eps,
               "total_T_per_sequence": mean_se(totals), "sets": safe("sets", lambda: set_summary(chosen, models, sets, own_eps)),
               "pairs": pairs, "behaviour": safe("behaviour", lambda: behaviour_summary(steplog.steps, own, models.get(args.probe_name), gen_len)),
               "seconds": time.time() - t0, "batched_forwards": run.calls}
        summary["decoders"][name] = res
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        log(f"  done in {time.time() - t0:.0f} s; total T per sequence {res['total_T_per_sequence']['mean']:.3f}")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    try:
        write_markdown(os.path.join(args.out_dir, "summary.md"), summary)
        print(open(os.path.join(args.out_dir, "summary.md")).read())
    except Exception as exc:   # summary.json and the npz files are written; the markdown is a convenience
        log(f"summary.md failed: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
