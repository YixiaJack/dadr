"""Entropy-matched temperatures for the continuation arms (docs/13, 2026-12-02, direction B; the LOOT / ReMDM protocol:
compare decoders at the temperature where their samples have the real text's entropy).

  python scripts/llada/calibrate_temperature.py --dir $LLADA_ROOT/cont_cal --arms dusf8e gS ... --temps 0.9 1.0 1.1 1.25 1.4 \
      --out cal.json [--items-out items_main.txt --main-set cont_dev --shards 8 --seeds 0 1 2]

Reads <arm>-T<tau>.score.json (scripts/llada/score_continuation.py) for every tau, and the target entropy from gold.score.json
(the mean per-sample unigram entropy of the real continuations of the same prompts). Per arm: the entropy at each tau,
the tau* where the piecewise-linear entropy(tau) crosses the target (rounded to 0.01), the Gen PPL interpolated at tau*,
and a flag when the target lies outside the grid (tau* is then the end of the grid and the arm cannot match it).
With --items-out, writes the main phase's pool items <main set>_s<k>__<arm>-T<tau*>[-s<seed>]. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os


def interp(xs, ys, y):
    """x where the piecewise-linear y(x) first crosses y (xs ascending); None if outside."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if (y0 - y) * (y1 - y) <= 0 and y1 != y0:
            return x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--temps", nargs="+", required=True)
    p.add_argument("--target", type=float, default=None, help="default: gold.score.json entropy_sample")
    p.add_argument("--out", required=True)
    p.add_argument("--items-out", default=None)
    p.add_argument("--main-set", default="cont_dev")
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = p.parse_args()
    target = a.target
    if target is None:
        target = json.load(open(os.path.join(a.dir, "gold.score.json")))["entropy_sample"]
    out = {"target_entropy": target, "arms": {}}
    items = []
    for arm in a.arms:
        pts = []
        for t in a.temps:
            f = os.path.join(a.dir, "%s-T%s.score.json" % (arm, t))
            if os.path.exists(f):
                s = json.load(open(f))
                pts.append((float(t), s["entropy_sample"], s["gen_ppl"], s.get("rep4"), s.get("self_bleu4")))
        pts.sort()
        if len(pts) < 2:
            out["arms"][arm] = {"points": pts, "tau": None, "flag": "fewer than 2 temperatures scored"}
            continue
        xs, ys, pp = [q[0] for q in pts], [q[1] for q in pts], [q[2] for q in pts]
        tau = interp(xs, ys, target)
        flag = None
        if tau is None:
            if target > max(ys):
                tau, flag = xs[ys.index(max(ys))], "target above every scored entropy: tau = the grid's highest-entropy point"
            else:
                tau, flag = xs[ys.index(min(ys))], "target below every scored entropy: tau = the grid's lowest-entropy point"
        tau = round(tau, 2)
        ppl = None
        for (x0, y0, p0), (x1, y1, p1) in zip(zip(xs, ys, pp), zip(xs[1:], ys[1:], pp[1:])):
            if x0 <= tau <= x1:
                ppl = p0 + (tau - x0) * (p1 - p0) / (x1 - x0)
        out["arms"][arm] = {"points": [{"tau": q[0], "entropy": q[1], "gen_ppl": q[2], "rep4": q[3], "self_bleu4": q[4]}
                                       for q in pts], "tau": tau, "gen_ppl_at_tau": ppl, "flag": flag}
        for seed in a.seeds:
            for k in range(a.shards):
                items.append("%s_s%d__%s-T%s%s" % (a.main_set, k, arm, ("%.2f" % tau).rstrip("0").rstrip("."),
                                                   "" if seed == 0 else "-s%d" % seed))
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    if a.items_out:
        with open(a.items_out, "w") as fh:
            fh.write("\n".join(items) + "\n")
    print("target entropy %.3f" % target)
    for arm, v in out["arms"].items():
        pts = " ".join("T%.2f:%.3f" % (q["tau"], q["entropy"]) for q in v["points"]) if v["points"] and isinstance(v["points"][0], dict) else v["points"]
        print("%-8s tau* %s  %s  %s" % (arm, v["tau"], pts, v["flag"] or ""))


if __name__ == "__main__":
    main()
