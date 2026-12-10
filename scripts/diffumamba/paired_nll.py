"""Paired Gen PPL tests between any two arms (the quality scorer pairs every arm only with one reference).

Scores the per-prompt GPT-2 Large NLL of each (seed dir, arm) once, caches it as <cache>/<seed>__<arm>.pt, then runs
mamba2pd.quality.paired_bootstrap on all (seed, prompt) pairs of every requested pair `a:b` (ratio a / b).

    python scripts/order/paired_nll.py --dirs R/s0 R/s1 R/s2 --cache R/nll_cache \
        --pairs full8_T0.95:dist8 budget8:dusf8 --out R/paired.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from mamba2pd.quality import Scorer, continuation_texts, corpus_ppl, load_rows, paired_bootstrap


def cached_nll(scorer: Scorer, d: str, arm: str, cache: str, prefix_len: int):
    path = os.path.join(cache, f"{os.path.basename(d.rstrip('/'))}__{arm}.pt")
    if os.path.exists(path):
        return torch.load(path)
    rows = load_rows(os.path.join(d, f"{arm}.samples.jsonl"))
    scorer._load()
    texts = continuation_texts(rows, prefix_len, lambda ids: scorer.tok.decode(ids))
    nll, n, _ = scorer.score(texts)
    out = {"nll": nll, "n": n, "prompt_id": [r.get("prompt_id") for r in rows]}
    tmp = path + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, path)
    print(f"scored {d} {arm}: gen ppl {corpus_ppl(nll, n):.2f}", flush=True)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--pairs", nargs="+", required=True, help="a:b, ratio a / b")
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefix-len", type=int, default=256)
    p.add_argument("--scorer", default="gpt2-large")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    os.makedirs(a.cache, exist_ok=True)
    scorer = Scorer(a.scorer, batch_size=a.batch_size)
    res = {}
    for pair in a.pairs:
        x, y = pair.split(":")
        xs, ys = [], []
        for d in a.dirs:
            cx, cy = cached_nll(scorer, d, x, a.cache, a.prefix_len), cached_nll(scorer, d, y, a.cache, a.prefix_len)
            if cx["prompt_id"] != cy["prompt_id"]:
                raise SystemExit(f"{d}: {x} and {y} are not aligned by prompt")
            xs.append(cx)
            ys.append(cy)
        cat = lambda cs, k: torch.cat([c[k] for c in cs])
        res[pair] = paired_bootstrap(cat(xs, "nll"), cat(xs, "n"), cat(ys, "nll"), cat(ys, "n"), n_boot=a.n_boot)
        r = res[pair]
        print(f"{pair:32} ratio {r['ppl_ratio']:.3f} [{r['ppl_ratio_ci95'][0]:.3f},{r['ppl_ratio_ci95'][1]:.3f}] "
              f"win {r['win_rate']:.3f}", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
