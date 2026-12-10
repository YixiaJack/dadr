"""Unblind the verdicts of a pairwise judge on packets from make_judge_packets.py (docs/13, 2026-12-02, direction E).

  python scripts/llada/score_judge_packets.py --key key.json --verdicts 'verdict_*.json' --out summary.json

Each verdict file is a JSON list of {"id", "better": 1 | 2, "confidence": 1-3, "reason"}. Per pair a:b: how often the
judge preferred a (win rate, with a 95% bootstrap interval over the items and a two-sided sign-test p), the same
weighted by confidence, and the share of high-confidence (3) verdicts; overall: how often position 1 was chosen.
Standard library only.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random


def sign_p(k, n):
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--key", required=True)
    p.add_argument("--verdicts", required=True, help="glob of verdict files")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    key = json.load(open(a.key))["items"]
    V = {}
    for f in sorted(glob.glob(a.verdicts)):
        for v in json.load(open(f)):
            V[str(v["id"])] = v
    missing = [i for i in key if i not in V]
    by_pair, pos1 = {}, []
    for iid, k in key.items():
        if iid not in V:
            continue
        v = V[iid]
        b = int(v["better"]); c = int(v.get("confidence", 1))
        pos1.append(b == 1)
        a_won = b == k["a_is"]
        by_pair.setdefault("%s:%s" % (k["a"], k["b"]), []).append((a_won, c, k["prompt_id"], v.get("reason", "")))
    out = {"n_items": len(key), "n_judged": len(key) - len(missing), "missing": missing,
           "position1_rate": sum(pos1) / max(len(pos1), 1), "pairs": {}}
    rng = random.Random(0)
    for pair, rows in by_pair.items():
        w = [1.0 if r[0] else 0.0 for r in rows]
        n, k_ = len(w), int(sum(w))
        boots = sorted(sum(rng.choice(w) for _ in w) / n for _ in range(2000))
        cw = sum((1 if r[0] else -1) * r[1] for r in rows) / sum(r[1] for r in rows)
        out["pairs"][pair] = {"n": n, "a_win_rate": k_ / n, "ci95": [boots[50], boots[1949]], "sign_p": sign_p(k_, n),
                              "conf_weighted_margin": cw, "high_conf_share": sum(r[1] == 3 for r in rows) / n,
                              "reasons_when_a_lost": [r[3] for r in rows if not r[0]][:8],
                              "reasons_when_a_won": [r[3] for r in rows if r[0]][:8]}
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
    print("judged %d / %d, position-1 rate %.2f" % (out["n_judged"], out["n_items"], out["position1_rate"]))
    for pair, s in out["pairs"].items():
        print("%-14s a wins %.2f [%.2f, %.2f]  sign p %.3g  conf-weighted margin %+.2f  (n %d)" % (
            pair, s["a_win_rate"], s["ci95"][0], s["ci95"][1], s["sign_p"], s["conf_weighted_margin"], s["n"]))


if __name__ == "__main__":
    main()
