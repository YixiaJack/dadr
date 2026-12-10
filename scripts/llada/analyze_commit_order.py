"""Which positions and words a decoder writes, and in what order (the advisor's 11-24 question, docs/13 step 3):
does it write next to text that is already there, extend it forward or backward, or open new islands; which kinds of
token come first; does it go left to right.

  python scripts/llada/analyze_commit_order.py --set-dir $LLADA_ROOT/gsm8k_dev --prefix-len 192 \
      --arms conf1 conf8 eb2 rcB0 acmin8 acmax8 anc4r anc4l --out commit_order_gsm8k.json

Reads <arm>.commits.jsonl (per pass the committed absolute positions) and <arm>.samples.jsonl (the final ids; for
arms without revision sweeps the committed token is the final one). Per committed position, at the pass it was written
(positions written in the same pass do not count as already written; the prompt counts as written):
  neighbours: "after" (left neighbour written, right not: extends the text rightward), "before" (right written, left
  not: extends it leftward), "gap" (both written), "island" (neither);
  token kind: newline/space, punctuation, digit, end-of-text, function word (a fixed list), other word;
by thirds of the row's passes (early / middle / late). Positions written in one pass are grouped into runs of
consecutive positions and a run is classified by the neighbours of its two ends (a phrase written at once is one unit). Also the Spearman correlation between pass index and position per
row (1 = strictly left to right), averaged over rows.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics

EOS = {126081, 126348}
FUNC = set("""a an the of to in on at for from by with and or but if as is are was were be been being it its this that these
those he she they we you i his her their our your my me him them us not no so than then there here what which who whom whose
when where why how all any each some can could will would shall should may might must do does did have has had""".split())


def kind(s: str, tid: int) -> str:
    if tid in EOS:
        return "eos"
    t = s.strip()
    if t == "":
        return "space"
    if re.fullmatch(r"[\d.,]+", t) and any(ch.isdigit() for ch in t):
        return "digit"
    if re.fullmatch(r"[^\w\s]+", t):
        return "punct"
    if t.lower() in FUNC:
        return "func"
    return "word"


def spearman(x, y):
    n = len(x)
    if n < 3:
        return None
    rx = {v: r for r, v in enumerate(sorted(range(n), key=lambda i: x[i]))}
    ry = {v: r for r, v in enumerate(sorted(range(n), key=lambda i: y[i]))}
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set-dir", required=True)
    p.add_argument("--prefix-len", type=int, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    p.add_argument("--max-rows", type=int, default=500)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    cache = {}

    def tstr(i):
        if i not in cache:
            cache[i] = tok.decode([i])
        return cache[i]

    P = a.prefix_len
    out = {}
    for arm in a.arms:
        cf, sf = os.path.join(a.set_dir, arm + ".commits.jsonl"), os.path.join(a.set_dir, arm + ".samples.jsonl")
        if not (os.path.exists(cf) and os.path.exists(sf)):
            out[arm] = {"missing": True}
            continue
        ids = {}
        for line in open(sf):
            s = json.loads(line)
            ids[int(s["id"])] = s["ids"]
        nb = {ph: {"after": 0, "before": 0, "gap": 0, "island": 0} for ph in ("early", "middle", "late", "all")}
        kd = {ph: {} for ph in ("early", "middle", "late", "all")}
        rhos, rhos_blk, first_words, run_len = [], [], {}, []
        for r_i, line in enumerate(open(cf)):
            if r_i >= a.max_rows:
                break
            c = json.loads(line)
            row = ids[int(c["id"])]
            G = len(row) - P
            written = [False] * G
            steps = c["steps"]
            T = len(steps)
            xs, ys = [], []
            for t, st in enumerate(steps):
                pos = [q - P for q in st["positions"] if q >= P]
                ph = "early" if t < T / 3 else ("middle" if t < 2 * T / 3 else "late")
                runs, cur = [], []
                for q in sorted(pos):                      # maximal runs of consecutive positions written in this pass
                    if cur and q == cur[-1] + 1:
                        cur.append(q)
                    else:
                        if cur:
                            runs.append(cur)
                        cur = [q]
                if cur:
                    runs.append(cur)
                cat_of = {}
                for run in runs:                           # a run is classified by the neighbours of its two ends
                    left = True if run[0] == 0 else written[run[0] - 1]
                    right = False if run[-1] == G - 1 else written[run[-1] + 1]
                    cat = "gap" if (left and right) else "after" if left else "before" if right else "island"
                    run_len.append(len(run))
                    for q in run:
                        cat_of[q] = cat
                for q in pos:
                    cat = cat_of[q]
                    tid = row[P + q]
                    k = kind(tstr(tid), tid)
                    for phx in (ph, "all"):
                        nb[phx][cat] += 1
                        kd[phx][k] = kd[phx].get(k, 0) + 1
                    xs.append(t); ys.append(q)
                    if t == 0:
                        w = tstr(tid).strip() or repr(tstr(tid))
                        first_words[w] = first_words.get(w, 0) + 1
                for q in pos:
                    written[q] = True
            rho = spearman(xs, ys)
            if rho is not None:
                rhos.append(rho)
            blocks = {}
            for x_, y_ in zip(xs, ys):
                blocks.setdefault(y_ // 32, ([], []))
                blocks[y_ // 32][0].append(x_); blocks[y_ // 32][1].append(y_)
            for bx, by in blocks.values():
                if len(set(bx)) >= 3:
                    rb = spearman(bx, by)
                    if rb is not None:
                        rhos_blk.append(rb)

        def frac(d):
            n = sum(d.values()) or 1
            return {k: round(v / n, 3) for k, v in sorted(d.items())}
        out[arm] = {"neighbours": {ph: frac(v) for ph, v in nb.items()}, "token_kind": {ph: frac(v) for ph, v in kd.items()},
                    "left_to_right_rho": round(statistics.fmean(rhos), 3) if rhos else None,
                    "within_32_rho": round(statistics.fmean(rhos_blk), 3) if rhos_blk else None,
                    "mean_run_len": round(statistics.fmean(run_len), 2) if run_len else None,
                    "first_pass_top_tokens": sorted(first_words.items(), key=lambda kv: -kv[1])[:12]}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("%-8s %6s %6s %5s | %-34s | %-50s | %s" % ("arm", "L2R", "in32", "run", "neighbours (all): after/before/gap/island", "early tokens: digit/punct/space/eos/func/word", "first-pass top"))
    for arm, v in out.items():
        if v.get("missing"):
            print(arm, "missing"); continue
        n, e = v["neighbours"]["all"], v["token_kind"]["early"]
        print("%-8s %6s %6s %5s | %.2f / %.2f / %.2f / %.2f %16s | %.2f / %.2f / %.2f / %.2f / %.2f / %.2f %10s | %s" % (
            arm, v["left_to_right_rho"], v["within_32_rho"], v["mean_run_len"], n.get("after", 0), n.get("before", 0), n.get("gap", 0), n.get("island", 0), "",
            e.get("digit", 0), e.get("punct", 0), e.get("space", 0), e.get("eos", 0), e.get("func", 0), e.get("word", 0), "",
            ", ".join("%s×%d" % kv for kv in v["first_pass_top_tokens"][:6])))


if __name__ == "__main__":
    main()
