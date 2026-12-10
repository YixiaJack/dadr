"""How close is a blocked Gibbs redraw to the leave-one-out conditional? (docs/13, 2026-12-02, direction A)

A sweep of the revision step remasks a group B of positions and redraws each i in B from p(x_i | x_{-B}). Exact
single-site Gibbs needs the leave-one-out conditional p(x_i | x_{-i}), one forward per position (LOOT, arXiv 2611.19127,
trains a new architecture to get them all in one pass). For a standard masked-diffusion model the error of the blocked
redraw at i is KL( p(x_i | x_{-i}) || p(x_i | x_{-B}) ): the interference of the other masked positions of B on i.
This script measures it on decoded (or real) texts, for spaced blocks {j : j = r mod k} and for random blocks of the
same size, k in --spacings:

  for each row and k: one forward with the spaced block masked, `--per-block` positions i of it each forwarded with only
  i masked (LOO), and the same for a random block of the same size; per position: KL(LOO || block), TV, top-1 agreement,
  the LOO and block entropies, the nearest other masked position.

It also fits the pairwise model the revision's adaptive groups use (`--gibbs-groups adaptive`, policy.InterferenceBudget
format): log D(j -> i) = c0 + w[distance bin |i - j|] + a log(H_j + eps) + b log(H_i + eps), with the block KL at i
modelled as the sum of D(j -> i) over the other masked j within 100 positions (pairwise additivity), fitted on all
records by least squares in log space. Entropies are untempered.

  python scripts/bench/gibbs_block_probe.py --llada GSAI-ML/LLaDA-8B-Base --samples <arm>.samples.jsonl \
      --prefix-len 320 --length 1088 --n-rows 48 --out-dir <dir>
  (--gold-prompts <cont prompts jsonl>: measure on the real continuations instead of --samples)

Outputs: records.npz, block_probe.json (summary by spacing and kind; the fitted pair model under "pair_model"), .md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

DIST_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 100000))
EOS = (126081, 126348)
EPS = 1e-4


def _bin(d: int) -> int:
    for k, (lo, hi) in enumerate(DIST_BINS):
        if lo <= d <= hi:
            return k
    return len(DIST_BINS) - 1


def kl_tv(lp_ref: torch.Tensor, lp_q: torch.Tensor):
    a, b = lp_ref.float(), lp_q.float()
    pa, pb = a.exp(), b.exp()
    kl = torch.where(pa > 0, pa * (a - torch.where(torch.isfinite(b), b, torch.full_like(b, -1e4))), torch.zeros_like(a)).sum(-1)
    tv = 0.5 * (pa - pb).abs().sum(-1)
    return kl, tv


def entropy(lp: torch.Tensor) -> torch.Tensor:
    x = lp.float(); p = x.exp()
    return -torch.where(p > 0, p * x, torch.zeros_like(x)).sum(-1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llada", required=True)
    p.add_argument("--samples", default=None, help="decoded rows (mamba2pd.eval --dump-samples): full ids incl. prefix")
    p.add_argument("--gold-prompts", default=None, help="continuation prompts jsonl: use prompt ids + re-encoded gold text")
    p.add_argument("--prefix-len", type=int, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--n-rows", type=int, default=48)
    p.add_argument("--spacings", default="2,3,4,6,8,12,16,24,32,48")
    p.add_argument("--per-block", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(a.seed)
    from mamba2pd import llada_adapter
    frozen = llada_adapter.load_frozen_llada(a.llada)
    dev = frozen.device
    M = llada_adapter.MASK_ID
    P, L = int(a.prefix_len), int(a.length)

    rows = []
    if a.gold_prompts:
        for line in open(a.gold_prompts):
            if not line.strip():
                continue
            r = json.loads(line)
            g = frozen.tokenizer(r["gold_text"], add_special_tokens=False)["input_ids"][: L - P]
            ids = list(r["ids"][:P]) + g + [EOS[0]] * (L - P - len(g))
            rows.append(ids)
            if len(rows) >= a.n_rows:
                break
    else:
        for line in open(a.samples):
            if line.strip():
                rows.append(json.loads(line)["ids"][:L])
            if len(rows) >= a.n_rows:
                break

    @torch.no_grad()
    def fwd(xs: list, want: list) -> list:
        """Forward each sequence of xs and keep only the log-probs at its positions want[n] (CPU float32)."""
        out = []
        for s0 in range(0, len(xs), a.batch):
            x = torch.tensor(xs[s0:s0 + a.batch], dtype=torch.long, device=dev)
            lp = frozen(x)
            for b in range(x.shape[0]):
                out.append(lp[b, torch.tensor(want[s0 + b], device=dev)].float().cpu())
            del lp
        return out

    spacings = [int(k) for k in a.spacings.split(",")]
    rec = {k: [] for k in ("row", "k", "kind", "pos", "kl", "tv", "agree", "H_loo", "H_blk", "nn", "n_near8")}
    nb_rec = []          # for the fit: per record, list of (bin, log H_j) of other masked j within 100
    t0 = time.time()
    for ri, ids in enumerate(rows):
        gen = ids[P:]
        G = next((j for j, t in enumerate(gen) if t in EOS), len(gen))     # positions before the first EOS
        if G < 64:
            continue
        for k in spacings:
            for kind in ("spaced", "random"):
                if kind == "spaced":
                    r0 = rng.randrange(k)
                    block = [j for j in range(r0, G, k)]
                else:
                    block = sorted(rng.sample(range(G), max(1, len(range(0, G, k)))))
                chosen = rng.sample(block, min(a.per_block, len(block)))
                xb = list(ids)
                for j in block:
                    xb[P + j] = M
                xs = [xb]
                for i in chosen:
                    xl = list(ids); xl[P + i] = M; xs.append(xl)
                outs = fwd(xs, [[P + j for j in block]] + [[P + i] for i in chosen])
                bset = np.asarray(block)
                where = {j: n_ for n_, j in enumerate(block)}
                lp_blk = outs[0]                                          # [|block|, V]
                Hb_all = {j: None for j in block}
                for n_, i in enumerate(chosen):
                    lp_loo = outs[1 + n_][0]
                    lb = lp_blk[where[i]]
                    kl, tv = kl_tv(lp_loo[None], lb[None])
                    Hl, Hbk = float(entropy(lp_loo[None])[0]), float(entropy(lb[None])[0])
                    others = bset[bset != i]
                    d = np.abs(others - i)
                    rec["row"].append(ri); rec["k"].append(k); rec["kind"].append(0 if kind == "spaced" else 1)
                    rec["pos"].append(i); rec["kl"].append(float(kl[0])); rec["tv"].append(float(tv[0]))
                    rec["agree"].append(int(int(lp_loo.argmax()) == int(lb.argmax())))
                    rec["H_loo"].append(Hl); rec["H_blk"].append(Hbk)
                    rec["nn"].append(int(d.min()) if d.size else 10 ** 6); rec["n_near8"].append(int((d <= 8).sum()))
                    near = others[d <= 100]
                    if near.size:
                        for j in near:
                            if Hb_all[int(j)] is None:
                                Hb_all[int(j)] = float(entropy(lp_blk[where[int(j)]][None])[0])
                        nb_rec.append([( _bin(abs(int(j) - i)), math.log(Hb_all[int(j)] + EPS)) for j in near])
                    else:
                        nb_rec.append([])
        if ri % 8 == 0:
            print(f"row {ri + 1}/{len(rows)}: {len(rec['kl'])} records, {time.time() - t0:.0f}s", flush=True)

    R = {k: np.asarray(v) for k, v in rec.items()}
    np.savez_compressed(os.path.join(a.out_dir, "records.npz"), **R)

    # ---- summary by spacing and kind
    summ = {"source": "gold" if a.gold_prompts else a.samples, "n_rows": len(rows), "by_spacing": []}
    for k in spacings:
        for kind, kn in ((0, "spaced"), (1, "random")):
            m = (R["k"] == k) & (R["kind"] == kind)
            if not m.any():
                continue
            summ["by_spacing"].append({"k": k, "kind": kn, "n": int(m.sum()), "kl_mean": float(R["kl"][m].mean()),
                                       "kl_median": float(np.median(R["kl"][m])), "tv_mean": float(R["tv"][m].mean()),
                                       "agree": float(R["agree"][m].mean()), "H_loo_mean": float(R["H_loo"][m].mean()),
                                       "nn_median": float(np.median(R["nn"][m]))})

    # ---- fit log D(j -> i) = c0 + w[bin] + a log H_j + b log H_i on log KL_i = log sum_j D(j -> i)
    keep = [n for n, nb in enumerate(nb_rec) if nb and R["kl"][n] > 1e-8]
    maxnb = max(len(nb_rec[n]) for n in keep)
    B = torch.full((len(keep), maxnb), -1, dtype=torch.long)
    LH = torch.zeros(len(keep), maxnb)
    for r_, n in enumerate(keep):
        for c_, (bn, lh) in enumerate(nb_rec[n]):
            B[r_, c_] = bn; LH[r_, c_] = lh
    lhi = torch.log(torch.tensor(R["H_loo"][keep], dtype=torch.float32) + EPS)
    y = torch.log(torch.tensor(R["kl"][keep], dtype=torch.float32))
    theta = torch.zeros(1 + len(DIST_BINS) + 2, requires_grad=True)
    with torch.no_grad():
        theta[0] = float(y.mean()) - 2.0
    opt = torch.optim.Adam([theta], lr=0.05)
    valid = B >= 0
    for step in range(3000):
        w = theta[1:1 + len(DIST_BINS)]
        logd = theta[0] + w[B.clamp(min=0)] + theta[-2] * LH + theta[-1] * lhi[:, None]
        logd = torch.where(valid, logd, torch.full_like(logd, -1e9))
        pred = torch.logsumexp(logd, dim=1)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        w = theta[1:1 + len(DIST_BINS)]
        logd = torch.where(valid, theta[0] + w[B.clamp(min=0)] + theta[-2] * LH + theta[-1] * lhi[:, None],
                           torch.full_like(LH, -1e9))
        pred = torch.logsumexp(logd, dim=1)
        r2 = 1.0 - float(((pred - y) ** 2).mean() / y.var())
    summ["pair_fit"] = {"loss": float(loss), "r2_log": r2, "n_records": len(keep),
                        "note": "log D(j->i) = c0 + w[bin|i-j|] + a log(H_j+eps) + b log(H_i+eps); block KL_i = sum_j D(j->i)"}
    summ["pair_model"] = {"distance+entropies": [float(v) for v in theta.detach()]}
    summ["pair_model_features"] = {"distance_bins": [list(b) for b in DIST_BINS], "eps": EPS}
    with open(os.path.join(a.out_dir, "block_probe.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    lines = ["| k | kind | n | KL mean | KL median | TV mean | top-1 agree | H(LOO) | nearest masked (median) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for e in summ["by_spacing"]:
        lines.append("| %d | %s | %d | %.4f | %.5f | %.3f | %.3f | %.2f | %.0f |" % (
            e["k"], e["kind"], e["n"], e["kl_mean"], e["kl_median"], e["tv_mean"], e["agree"], e["H_loo_mean"], e["nn_median"]))
    lines.append("")
    lines.append("pair fit: R^2 (log) %.3f on %d records; coefficients %s" % (r2, len(keep),
                 ", ".join("%.3f" % v for v in summ["pair_model"]["distance+entropies"])))
    open(os.path.join(a.out_dir, "block_probe.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
