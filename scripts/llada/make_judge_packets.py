"""Blinded pairwise judging packets for a human-like-text judge (docs/13, 2026-12-02, direction E; used for the Claude
judge, whose verdicts are unblinded by score_judge_packets.py).

  python scripts/llada/make_judge_packets.py --set-dir $LLADA_ROOT/cont_dev --prompts $LLADA_PROMPTS/cont_dev.jsonl \
      --prefix-len 320 --pairs dusAu:dusf8 dusAu:gold --n 50 --per-packet 25 --out-dir <dir>

For each pair a:b and each of --n prompts (drawn with --seed, the same prompts for every pair), one item: the prefix and
the two continuations in random order as "Continuation 1" / "Continuation 2". Continuations are cut at the first
end-of-text and both cut to the same length (the shorter one's, at most --max-chars, at a word boundary) so length does
not give a system away. Items of all pairs are shuffled together into packets (packet_XX.json); key.json maps every
item id to (pair, prompt id, which side is a) and never goes to the judge.
"""
from __future__ import annotations

import argparse
import json
import os
import random

EOS_IDS = (126081, 126348)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set-dir", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--prefix-len", type=int, required=True)
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--per-packet", type=int, default=25)
    p.add_argument("--max-chars", type=int, default=1500)
    p.add_argument("--prefix-chars", type=int, default=1200)
    p.add_argument("--model", default="GSAI-ML/LLaDA-8B-Base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
    cache = {}

    def texts(arm):
        if arm not in cache:
            tf = os.path.join(a.set_dir, arm + ".texts.jsonl")
            if arm == "gold":
                cache[arm] = {i: r["gold_text"] for i, r in enumerate(prompts)}
            elif os.path.exists(tf):                       # plain texts, e.g. the autoregressive reference
                cache[arm] = {int(json.loads(l)["prompt_id"]): json.loads(l)["text"] for l in open(tf) if l.strip()}
            else:
                d = {}
                for line in open(os.path.join(a.set_dir, arm + ".samples.jsonl")):
                    s = json.loads(line)
                    gen = s["ids"][a.prefix_len:]
                    cut = next((k for k, t in enumerate(gen) if t in EOS_IDS), len(gen))
                    d[int(s["prompt_id"])] = tok.decode(gen[:cut], skip_special_tokens=True)
                cache[arm] = d
        return cache[arm]

    def trim(t, n):
        t = t.strip()
        if len(t) <= n:
            return t
        cut = t.rfind(" ", 0, n)
        return t[: cut if cut > n * 0.8 else n]

    rng = random.Random(a.seed)
    pairs = [tuple(q.split(":")) for q in a.pairs]
    common = set(range(len(prompts)))
    for x, y in pairs:
        common &= set(texts(x)) & set(texts(y))
    pids = sorted(rng.sample(sorted(common), min(a.n, len(common))))
    items, key = [], {}
    for x, y in pairs:
        for pid in pids:
            tx, ty = texts(x)[pid].strip(), texts(y)[pid].strip()
            n = min(a.max_chars, len(tx), len(ty))
            tx, ty = trim(tx, n), trim(ty, n)
            a_first = rng.random() < 0.5
            iid = "%05d" % rng.randrange(10 ** 5)
            while iid in key:
                iid = "%05d" % rng.randrange(10 ** 5)
            pre = prompts[pid].get("prompt_text", "").strip()
            pre = pre if len(pre) <= a.prefix_chars else "…" + pre[-a.prefix_chars:]
            items.append({"id": iid, "beginning": pre, "continuation_1": tx if a_first else ty,
                          "continuation_2": ty if a_first else tx})
            key[iid] = {"a": x, "b": y, "prompt_id": pid, "a_is": 1 if a_first else 2, "chars": n}
    rng.shuffle(items)
    os.makedirs(a.out_dir, exist_ok=True)
    for k in range(0, len(items), a.per_packet):
        with open(os.path.join(a.out_dir, "packet_%02d.json" % (k // a.per_packet)), "w") as fh:
            json.dump(items[k:k + a.per_packet], fh, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out_dir, "key.json"), "w") as fh:
        json.dump({"pairs": a.pairs, "prompt_ids": pids, "items": key}, fh, indent=1)
    print("%d items in %d packets; prompts %s" % (len(items), -(-len(items) // a.per_packet), pids[:10]))


if __name__ == "__main__":
    main()
