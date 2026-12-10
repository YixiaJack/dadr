"""Multi-seed summary for LLaDA continuation arms (docs/13, 2026-11-27), from the score files of
scripts/llada/score_continuation.py. Seed 0 of an arm is <arm>.score.json, seed k > 0 is <arm>-s<k>.score.json.

  python scripts/llada/compare_seeds.py --dir $LLADA_ROOT/cont_dev --arms C96 rand8 dusf8 dist8 --seeds 0 1 2 \
      --pairs C96:dusf8 C96:dist8 dusf8:rand8 dist8:rand8 C96:rand8

Per arm: MAUVE per seed, its mean and spread (max - min), pooled Gen PPL, and seed means of rep-4, Self-BLEU-4,
unigram entropy, degenerate rows, generated length. Per pair a:b: MAUVE mean difference, the larger of the two spreads,
on how many seeds a is higher, the Gen PPL ratio pooled over seeds with a 95% bootstrap interval over prompts (the
seeds of one prompt stay together), and the differences of rep-4 and Self-BLEU-4. Standard library + numpy only.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


def load(d, arm, seed):
    path = os.path.join(d, "%s.score.json" % (arm if seed == 0 else "%s-s%d" % (arm, seed)))
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--pairs", nargs="*", default=[])
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--json-out", default=None)
    a = p.parse_args()
    S = {arm: {s: load(a.dir, arm, s) for s in a.seeds} for arm in a.arms}
    gold = load(a.dir, "gold", 0)
    out = {"arms": {}, "pairs": {}}
    print("%-8s %5s %6s %8s  %-26s %6s %6s %7s %7s %6s %5s %6s" % (
        "arm", "seeds", "NFE", "GenPPL", "MAUVE per seed", "mean", "spread", "rep4", "SBLEU4", "ent", "deg", "len"))
    if gold:
        print("%-8s %5s %6s %8.2f  %-26s %6s %6s %7.4f %7.4f %6.3f %5d %6s" % (
            "gold", "-", "-", gold["gen_ppl"], "-", "-", "-", gold["rep4"], gold["self_bleu4"], gold["entropy_sample"],
            gold["degenerate_rows"], "-"))
    for arm in a.arms:
        have = [s for s in a.seeds if S[arm][s]]
        if not have:
            print("%-8s pending" % arm)
            continue
        js = [S[arm][s] for s in have]
        mv = [j["mauve"] for j in js if "mauve" in j]
        nll = sum(sum(j["rows"]["nll_sum"]) for j in js)
        ntok = sum(sum(j["rows"]["n_tok"]) for j in js)
        row = {"seeds": have, "mauve": mv, "mauve_mean": float(np.mean(mv)) if mv else None,
               "mauve_spread": float(max(mv) - min(mv)) if mv else None, "gen_ppl": math.exp(nll / ntok),
               "rep4": float(np.mean([j["rep4"] for j in js])), "self_bleu4": float(np.mean([j["self_bleu4"] for j in js])),
               "entropy": float(np.mean([j["entropy_sample"] for j in js])),
               "degenerate_rows": int(sum(j["degenerate_rows"] for j in js)), "n": int(sum(j["n"] for j in js)),
               "mean_nfe": float(np.mean([j.get("mean_nfe", 0) for j in js])),
               "mean_gen_tokens": float(np.mean([j.get("mean_gen_tokens", 0) for j in js]))}
        out["arms"][arm] = row
        print("%-8s %5d %6.1f %8.2f  %-26s %6.3f %6.3f %7.4f %7.4f %6.3f %5d %6.0f" % (
            arm, len(have), row["mean_nfe"], row["gen_ppl"], " ".join("%.3f" % v for v in mv), row["mauve_mean"] or 0,
            row["mauve_spread"] or 0, row["rep4"], row["self_bleu4"], row["entropy"], row["degenerate_rows"],
            row["mean_gen_tokens"]))
    rng = np.random.default_rng(0)
    print()
    for q in a.pairs:
        x, y = q.split(":")
        seeds = [s for s in a.seeds if S.get(x, {}).get(s) and S.get(y, {}).get(s)]
        if not seeds:
            print("%s : %s pending" % (x, y))
            continue
        acc = {}                                   # prompt id -> [nll_x, tok_x, nll_y, tok_y] summed over the common seeds
        for s in seeds:
            rx, ry = S[x][s]["rows"], S[y][s]["rows"]
            iy = {pid: j for j, pid in enumerate(ry["prompt_id"])}
            for i, pid in enumerate(rx["prompt_id"]):
                if pid in iy and rx["n_tok"][i] > 0 and ry["n_tok"][iy[pid]] > 0:
                    v = acc.setdefault(pid, [0.0, 0.0, 0.0, 0.0])
                    v[0] += rx["nll_sum"][i]; v[1] += rx["n_tok"][i]; v[2] += ry["nll_sum"][iy[pid]]; v[3] += ry["n_tok"][iy[pid]]
        M = np.array(list(acc.values()))
        ratio = lambda m: math.exp(m[:, 0].sum() / m[:, 1].sum() - m[:, 2].sum() / m[:, 3].sum())
        bs = np.sort([ratio(M[rng.integers(0, len(M), len(M))]) for _ in range(a.boot)])
        mx = [S[x][s]["mauve"] for s in seeds]; my = [S[y][s]["mauve"] for s in seeds]
        spread = max(max(mx) - min(mx), max(my) - min(my))
        f = lambda arm, key: float(np.mean([S[arm][s][key] for s in seeds]))
        r = {"seeds": seeds, "mauve_diff": float(np.mean(mx) - np.mean(my)), "spread": float(spread),
             "seeds_higher": int(sum(u > v for u, v in zip(mx, my))), "ppl_ratio": ratio(M),
             "ppl_ratio_ci95": [float(bs[int(0.025 * a.boot)]), float(bs[int(0.975 * a.boot)])], "n_prompts": int(len(M)),
             "rep4_diff": f(x, "rep4") - f(y, "rep4"), "self_bleu4_diff": f(x, "self_bleu4") - f(y, "self_bleu4"),
             "degenerate_diff": int(sum(S[x][s]["degenerate_rows"] - S[y][s]["degenerate_rows"] for s in seeds))}
        out["pairs"][q] = r
        print("%-6s : %-6s MAUVE %+.3f (spread %.3f, higher on %d/%d seeds) | Gen PPL ratio %.3f [%.3f, %.3f] | rep-4 %+.4f"
              " | Self-BLEU %+.4f | degenerate rows %+d" % (x, y, r["mauve_diff"], spread, r["seeds_higher"], len(seeds),
                                                           r["ppl_ratio"], *r["ppl_ratio_ci95"], r["rep4_diff"],
                                                           r["self_bleu4_diff"], r["degenerate_diff"]))
    if a.json_out:
        with open(a.json_out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
