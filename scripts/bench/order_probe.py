"""What makes a good unmasking order? Measures the advisor's surrogates (Report 2 feedback, docs/03) on stored decoding
states of the frozen DiffuMamba, and which cheap signals predict them.

For --n-src random masked source positions i per state, --n-draws tokens are drawn from i's tempered distribution
(softmax(logp / T) over the full vocabulary, T = --temperature) and each draw is committed in a counterfactual forward.
For every other masked position j this gives
    D(i -> j)  = E_draw KL( p_j(. | x_i) || p_j )            (a) "the uncommitted positions' distributions do not change":
                                                               the expected disturbance; for a consistent model it is the
                                                               mutual information I(X_i; X_j | state), i.e. the error of
                                                               committing i and j in the same step from their marginals
    dH(i -> j) = H(p_j) - E_draw H(p_j(. | x_i))               the expected entropy reduction at j
    IG(i)      = sum_j dH(i -> j)                             (b) "maximum information gain" of committing i first
Cheap per-pair / per-source signals: |i - j|, the entropies H_i, H_j, top-1 probabilities, committed tokens between i
and j, the local density of masks, decoding progress. The probe reports how well each predicts D and IG (Spearman,
pooled and within distance bins; least-squares R^2 on held-out states for nested feature sets, with the coefficients the
decoding rules use), and an offline set-level check: among the sources of a held-out state, the commit set of 8 that
each selection strategy picks (random, lowest entropy, a distance gate, greedy minimum predicted interference, highest
predicted IG, oracle minimum interference) scored by the TRUE summed interference D(a->b) + D(b->a) and the TRUE IG.

    PY="scripts/bench/order_probe.py --diffumamba-ckpt <final.pt> --traces <tv run>/round0 --members x8 --max-states 400 \\
        --temperature 0.9 --out docs/results/.../order_probe.json --pairs-out .../order_probe_pairs.npz" \\
      scripts/hpc/submit.sh scripts/hpc/pyjob.sbatch --constraint=l40s
"""
import argparse
import json
import math
import random
import sys

import numpy as np
import torch

from mamba2pd.hooks import make_forward
from mamba2pd.trace import iter_trace_files, load_trace

DIST_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 100000))
EPS = 1e-4


def log(m):
    print(m, file=sys.stderr, flush=True)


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
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def dist_bin_onehot(dist):
    return np.stack([(dist >= lo) & (dist <= hi) for lo, hi in DIST_BINS], axis=1).astype(np.float64)


def fit_r2(X_tr, y_tr, X_te, y_te):
    """Least squares with an intercept; R^2 on the held-out rows and the coefficients (intercept first)."""
    A_tr = np.concatenate([np.ones((len(X_tr), 1)), X_tr], axis=1)
    A_te = np.concatenate([np.ones((len(X_te), 1)), X_te], axis=1)
    coef, *_ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
    pred = A_te @ coef
    ss_res = float(((y_te - pred) ** 2).sum())
    ss_tot = float(((y_te - y_te.mean()) ** 2).sum())
    return (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")), coef


def tempered(logp_rows, T):
    """[n, V] model log-probs -> log of softmax(logp / T) over the full vocabulary (the mask column is ~ -1e6)."""
    return torch.log_softmax(logp_rows.float() / T, dim=-1)


def entropy(lp):
    return -(lp.exp() * lp).nan_to_num(0.0).sum(-1)


def pair_features(P):
    """The per-pair design matrices of the nested models for log D (see main): name -> [n, k]."""
    lHi, lHj = np.log(P["H_i"] + EPS), np.log(P["H_j"] + EPS)
    db = dist_bin_onehot(P["dist"])
    btw = np.log1p(P["n_between"])
    prog = P["progress"][:, None]
    return {
        "distance": db,
        "entropies": np.stack([lHi, lHj], 1),
        "distance+entropies": np.concatenate([db, np.stack([lHi, lHj], 1)], 1),
        "distance+entropies+between": np.concatenate([db, np.stack([lHi, lHj, btw], 1)], 1),
        "distance+entropies+between+progress": np.concatenate([db, np.stack([lHi, lHj, btw], 1), prog], 1),
    }


def source_features(S):
    lH = np.log(S["H"] + EPS)
    return {
        "entropy": np.stack([lH], 1),
        "entropy+density": np.stack([lH, S["dens8"], S["dens32"]], 1),
        "entropy+density+gap": np.stack([lH, S["dens8"], S["dens32"], np.log1p(S["gap"])], 1),
        "entropy+density+gap+progress": np.stack([lH, S["dens8"], S["dens32"], np.log1p(S["gap"]), S["progress"]], 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diffumamba-ckpt", required=True)
    p.add_argument("--diffumamba-config", default=None)
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--members", nargs="*", default=["x8"], help="trace members to take states from (x8: the random-order "
                   "fixed-rate reference sampler's own states); empty = all")
    p.add_argument("--max-states", type=int, default=400)
    p.add_argument("--n-src", type=int, default=24, help="source positions per state")
    p.add_argument("--n-draws", type=int, default=4, help="token draws per source (the expectation over x_i)")
    p.add_argument("--batch-size", type=int, default=8, help="counterfactual rows per forward")
    p.add_argument("--temperature", type=float, default=0.9, help="the distributions are softmax(logp / T), full vocabulary")
    p.add_argument("--prefix-len", type=int, default=256)
    p.add_argument("--set-size", type=int, default=8, help="commit-set size of the offline set-level check")
    p.add_argument("--max-pair-dist", type=int, default=128, help="per-pair records only for |i - j| <= this (IG uses every j)")
    p.add_argument("--test-frac", type=float, default=0.25, help="share of states held out for R^2 and the set-level check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--pairs-out", default="", help="npz with the per-pair and per-source arrays")
    args = p.parse_args()
    T = args.temperature if args.temperature > 0 else 1.0
    from mamba2pd.diffumamba_adapter import default_config_path, load_frozen_diffumamba
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_frozen_diffumamba(args.diffumamba_config or default_config_path(args.diffumamba_ckpt), args.diffumamba_ckpt, dev)
    mask_index = model.mask_index
    fwd = make_forward(model, None)
    files = iter_trace_files(args.traces, label_sources=["expert_e8"], members=args.members or None)
    rng = random.Random(args.seed)
    rng.shuffle(files)
    files = files[: args.max_states]
    log(f"{len(files)} states (members {args.members}); T {T}; n_src {args.n_src}; n_draws {args.n_draws}")

    pairs = {k: [] for k in ("state", "src", "dist", "D", "dH", "H_i", "H_j", "top1_i", "top1_j", "n_between", "progress")}
    srcs_rec = {k: [] for k in ("state", "pos", "IG", "IG_kl", "H", "top1", "dens8", "dens32", "gap", "progress", "n_masked")}
    setmats = []          # per state: source positions, entropies, the D matrix among sources, IG per source
    for si, f in enumerate(files):
        d = load_trace(f)
        x = d["x"].long().to(dev)[None]
        L = x.shape[1]
        masked = (x == mask_index)[0]
        mpos = masked.nonzero(as_tuple=True)[0]
        nm = int(mpos.numel())
        if nm < 4:
            continue
        gen_len = max(L - args.prefix_len, 1)
        progress = 1.0 - nm / gen_len
        with torch.no_grad():
            lp0_all = fwd(x, masked.float().mean()[None])[0]
        lp0 = tempered(lp0_all[mpos], T)                         # [nm, V]
        H0 = entropy(lp0)
        top1 = lp0.max(-1).values.exp()
        col = torch.full((L,), -1, dtype=torch.long, device=dev)
        col[mpos] = torch.arange(nm, device=dev)
        g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + si)
        k = min(args.n_src, nm)
        src = mpos[torch.randperm(nm, generator=g)[:k].to(dev)]
        draws = torch.multinomial(lp0[col[src]].exp().cpu(), args.n_draws, replacement=True, generator=g).to(dev)   # [k, M]
        rows_pos = src.repeat_interleave(args.n_draws)
        rows_tok = draws.reshape(-1)
        D_sum = torch.zeros(k, nm, device=dev)
        H1_sum = torch.zeros(k, nm, device=dev)
        for s0 in range(0, rows_pos.numel(), args.batch_size):
            pp, tt = rows_pos[s0 : s0 + args.batch_size], rows_tok[s0 : s0 + args.batch_size]
            xc = x.expand(pp.numel(), L).clone()
            xc[torch.arange(pp.numel(), device=dev), pp] = tt
            with torch.no_grad():
                lp1_all = fwd(xc, (xc == mask_index).float().mean(1))
            for r in range(pp.numel()):
                lp1 = tempered(lp1_all[r, mpos], T)
                kl = (lp1.exp() * (lp1 - lp0)).nan_to_num(0.0).sum(-1)
                si_row = (s0 + r) // args.n_draws
                D_sum[si_row] += kl
                H1_sum[si_row] += entropy(lp1)
        D = (D_sum / args.n_draws).float()
        dH = (H0[None] - H1_sum / args.n_draws).float()
        src_cols = col[src]
        D[torch.arange(k, device=dev), src_cols] = float("nan")       # j = i itself
        dH[torch.arange(k, device=dev), src_cols] = float("nan")
        IG = torch.nansum(dH, dim=1)
        IG_kl = torch.nansum(D, dim=1)
        committed = (~masked).float()
        committed[: args.prefix_len] = 1.0
        ccum = torch.cat([torch.zeros(1, device=dev), committed.cumsum(0)])
        mfloat = masked.float()
        mcum = torch.cat([torch.zeros(1, device=dev), mfloat.cumsum(0)])
        mpos_np = mpos.cpu().numpy()
        for a in range(k):
            i = int(src[a])
            lo8, hi8 = max(i - 8, 0), min(i + 9, L)
            lo32, hi32 = max(i - 32, 0), min(i + 33, L)
            dens8 = float((mcum[hi8] - mcum[lo8] - 1) / max(hi8 - lo8 - 1, 1))
            dens32 = float((mcum[hi32] - mcum[lo32] - 1) / max(hi32 - lo32 - 1, 1))
            comm_idx = (~masked).nonzero(as_tuple=True)[0]
            gap = int((comm_idx - i).abs().min()) if comm_idx.numel() else L
            srcs_rec["state"].append(si); srcs_rec["pos"].append(i); srcs_rec["IG"].append(float(IG[a]))
            srcs_rec["IG_kl"].append(float(IG_kl[a])); srcs_rec["H"].append(float(H0[col[i]])); srcs_rec["top1"].append(float(top1[col[i]]))
            srcs_rec["dens8"].append(dens8); srcs_rec["dens32"].append(dens32); srcs_rec["gap"].append(gap)
            srcs_rec["progress"].append(progress); srcs_rec["n_masked"].append(nm)
            js = mpos_np[(mpos_np != i) & (np.abs(mpos_np - i) <= args.max_pair_dist)]
            jc = col[torch.as_tensor(js, device=dev)]
            dist = np.abs(js - i)
            lo = np.minimum(js, i)
            hi = np.maximum(js, i)
            between = (ccum[torch.as_tensor(hi, device=dev)] - ccum[torch.as_tensor(lo + 1, device=dev)]).cpu().numpy()
            pairs["state"].append(np.full(len(js), si)); pairs["src"].append(np.full(len(js), i)); pairs["dist"].append(dist)
            pairs["D"].append(D[a, jc].cpu().numpy()); pairs["dH"].append(dH[a, jc].cpu().numpy())
            pairs["H_i"].append(np.full(len(js), float(H0[col[i]]))); pairs["H_j"].append(H0[jc].cpu().numpy())
            pairs["top1_i"].append(np.full(len(js), float(top1[col[i]]))); pairs["top1_j"].append(top1[jc].cpu().numpy())
            pairs["n_between"].append(between); pairs["progress"].append(np.full(len(js), progress))
        setmats.append({"state": si, "pos": src.cpu().numpy(), "H": H0[src_cols].cpu().numpy(),
                        "D": D[:, src_cols].cpu().numpy(), "IG": IG.cpu().numpy(), "progress": progress, "nm": nm})
        if (si + 1) % 20 == 0:
            log(f"  {si + 1} states, {sum(len(a) for a in pairs['D'])} pairs")

    P = {k: np.concatenate(v) for k, v in pairs.items()}
    S = {k: np.asarray(v, dtype=np.float64) for k, v in srcs_rec.items()}
    if args.pairs_out:
        np.savez_compressed(args.pairs_out, **{f"pair_{k}": v for k, v in P.items()}, **{f"src_{k}": v for k, v in S.items()})
    states = sorted(set(P["state"].tolist()))
    rs = random.Random(args.seed + 1)
    test_states = set(rs.sample(states, max(1, int(len(states) * args.test_frac))))
    te_p = np.isin(P["state"], list(test_states))
    te_s = np.isin(S["state"], list(test_states))
    out = {"n_states": len(states), "n_test_states": len(test_states), "n_pairs": int(len(P["D"])), "n_sources": int(len(S["IG"])),
           "temperature": T, "n_src": args.n_src, "n_draws": args.n_draws, "members": args.members,
           "D_mean": float(np.nanmean(P["D"])), "consistency": {}, "pairs_by_dist": {}, "pair_spearman": {}, "pair_spearman_within_dist": {},
           "pair_r2": {}, "pair_model": {}, "source_spearman": {}, "source_r2": {}, "source_model": {}, "set_level": {}}
    # consistency of the model: for a consistent model E KL(p_j|x_i || p_j) = E dH = I(X_i; X_j)
    ok = np.isfinite(P["D"]) & np.isfinite(P["dH"])
    out["consistency"] = {"spearman_D_dH": spearman(P["D"][ok], P["dH"][ok]), "mean_D": float(P["D"][ok].mean()),
                          "mean_dH": float(P["dH"][ok].mean()), "spearman_IG_IGkl": spearman(S["IG"], S["IG_kl"]),
                          "share_negative_dH": float((P["dH"][ok] < 0).mean())}
    for lo, hi in DIST_BINS:
        m = ok & (P["dist"] >= lo) & (P["dist"] <= hi)
        if m.sum() >= 20:
            out["pairs_by_dist"][f"{lo}-{hi}"] = {"n": int(m.sum()), "D_mean": float(P["D"][m].mean()), "D_median": float(np.median(P["D"][m])),
                                                 "dH_mean": float(P["dH"][m].mean()), "share_D_gt_0.1": float((P["D"][m] > 0.1).mean())}
    lD = np.log(P["D"] + EPS)
    feats = {"inv_dist": 1.0 / P["dist"], "H_i": P["H_i"], "H_j": P["H_j"], "min_H": np.minimum(P["H_i"], P["H_j"]),
             "H_i*H_j": P["H_i"] * P["H_j"], "low_top1_i": -P["top1_i"], "low_top1_j": -P["top1_j"],
             "n_between": -P["n_between"], "progress": P["progress"]}
    for name, v in feats.items():
        out["pair_spearman"][name] = spearman(v[ok], P["D"][ok])
    for lo, hi in DIST_BINS[:7]:
        m = ok & (P["dist"] >= lo) & (P["dist"] <= hi)
        if m.sum() >= 50:
            out["pair_spearman_within_dist"][f"{lo}-{hi}"] = {n: spearman(feats[n][m], P["D"][m]) for n in
                                                              ("H_i", "H_j", "min_H", "H_i*H_j", "n_between", "progress")}
    X = pair_features(P)
    for name, Xn in X.items():
        r2, coef = fit_r2(Xn[ok & ~te_p], lD[ok & ~te_p], Xn[ok & te_p], lD[ok & te_p])
        out["pair_r2"][name] = r2
        out["pair_model"][name] = coef.tolist()
    out["pair_model_features"] = {"distance_bins": [list(b) for b in DIST_BINS], "eps": EPS,
                                  "columns": "intercept, one-hot distance bins, log(H_i+eps), log(H_j+eps), log1p(n_between), progress",
                                  "target": "log(D + eps)"}
    # sources: what predicts the information gain
    sfe = {"H": S["H"], "low_top1": -S["top1"], "dens8": S["dens8"], "dens32": S["dens32"], "gap": S["gap"], "progress": S["progress"]}
    for name, v in sfe.items():
        out["source_spearman"][name] = spearman(v, S["IG"])
    lIG = np.log(np.clip(S["IG"], 0, None) + EPS)
    for name, Xn in source_features(S).items():
        r2, coef = fit_r2(Xn[~te_s], lIG[~te_s], Xn[te_s], lIG[te_s])
        out["source_r2"][name] = r2
        out["source_model"][name] = coef.tolist()
    out["source_model_features"] = {"columns": "intercept, log(H+eps), dens8, dens32, log1p(gap), progress", "target": "log(IG + eps)"}
    out["source_IG_quantiles"] = {f"q{q}": float(np.percentile(S["IG"], q)) for q in (10, 50, 90)}

    # offline set-level check on held-out states: which commit set of `set_size` among the sources each strategy picks,
    # scored by the true pairwise interference and the true IG
    pm = np.asarray(out["pair_model"]["distance+entropies"])
    sm = np.asarray(out["source_model"]["entropy"])

    def pred_D(dist, Hi, Hj):
        f = np.concatenate([[1.0], dist_bin_onehot(np.asarray([dist]))[0], [math.log(Hi + EPS), math.log(Hj + EPS)]])
        return math.exp(float(f @ pm))

    strategies = ("random", "lowest_entropy", "distance_gate", "min_pred_interference", "max_pred_IG", "oracle_min_interference")
    acc = {s: {"interference": [], "IG": [], "mean_H": []} for s in strategies}
    rr = random.Random(args.seed + 2)
    for sm_ in setmats:
        if sm_["state"] not in test_states:
            continue
        n = len(sm_["pos"])
        kk = min(args.set_size, n)
        if kk < 2:
            continue
        Dm = np.nan_to_num(sm_["D"], nan=0.0)
        I = Dm + Dm.T
        pos, H, IGv = sm_["pos"], sm_["H"], sm_["IG"]
        dist = np.abs(pos[:, None] - pos[None, :])
        predI = np.zeros((n, n))
        for a in range(n):
            for b in range(n):
                if a != b:
                    predI[a, b] = pred_D(dist[a, b], H[a], H[b]) + pred_D(dist[a, b], H[b], H[a])
        predIG = np.exp(sm[0] + sm[1] * np.log(H + EPS))

        def greedy(order, cost):
            chosen = [order[0]]
            for _ in range(kk - 1):
                rest = [c for c in order if c not in chosen]
                chosen.append(min(rest, key=lambda c: (sum(cost[c, s] for s in chosen), order.index(c))))
            return chosen

        base = list(range(n))
        rr.shuffle(base)
        picks = {
            "random": base[:kk],
            "lowest_entropy": list(np.argsort(H)[:kk]),
            "distance_gate": [],
            "min_pred_interference": greedy(base, predI),
            "max_pred_IG": list(np.argsort(-predIG)[:kk]),
            "oracle_min_interference": greedy(base, I),
        }
        for c in base:                                   # random order, skip anything adjacent to a kept position
            if len(picks["distance_gate"]) < kk and all(abs(int(pos[c]) - int(pos[s])) >= 2 for s in picks["distance_gate"]):
                picks["distance_gate"].append(c)
        for s_name, sel in picks.items():
            sel = list(sel)
            acc[s_name]["interference"].append(float(sum(I[a, b] for ai, a in enumerate(sel) for b in sel[ai + 1:])))
            acc[s_name]["IG"].append(float(IGv[sel].sum()))
            acc[s_name]["mean_H"].append(float(H[sel].mean()))
    for s_name, v in acc.items():
        if v["interference"]:
            out["set_level"][s_name] = {k: float(np.mean(x)) for k, x in v.items()} | {"n_states": len(v["interference"])}

    log(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}))
    for k in ("consistency", "pairs_by_dist", "pair_spearman", "pair_r2", "source_spearman", "source_r2", "set_level"):
        log(f"{k}: {json.dumps(out[k])}")
    print(json.dumps({k: out[k] for k in ("pair_r2", "source_r2", "set_level")}), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
