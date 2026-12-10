"""Task prompts for LLaDA-8B-Instruct (docs/13): chat template, left-padded to one prompt slot so mamba2pd.eval can run
with a fixed --prefix-len (the adapter hides the leading padding from attention).

  python scripts/llada/make_prompts.py --task gsm8k --split dev  --out-dir $EVAL_DIR/llada/prompts   # 500 train problems
  python scripts/llada/make_prompts.py --task gsm8k --split test --out-dir $EVAL_DIR/llada/prompts --shards 4

Rows: {"ids": [slot ids], "id": k, "gold": "<number>", "question": ...}. dev is drawn from GSM8K train (seed 0) for
development; test (1,319 problems) is kept for final numbers. A manifest records the slot, template and sources.
"""
from __future__ import annotations

import argparse
import json
import os
import random

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
EOS_ID = 126081


def gsm8k_rows(split: str, n: int, seed: int):
    from datasets import load_dataset
    if split == "test":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        idx = list(range(len(ds)))
    else:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    for k, i in enumerate(idx):
        q, a = ds[i]["question"], ds[i]["answer"]
        yield {"id": k, "source_index": int(i), "question": q, "gold": a.rpartition("####")[2].strip().replace(",", "")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.environ.get("LLADA_MODEL", "GSAI-ML/LLaDA-8B-Instruct"))
    p.add_argument("--task", default="gsm8k", choices=("gsm8k",))
    p.add_argument("--split", required=True, choices=("dev", "test"))
    p.add_argument("--n", type=int, default=500, help="dev: number of train problems")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--slot", type=int, default=0, help="prompt slot (0: the longest prompt rounded up to 16)")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    rows = list(gsm8k_rows(a.split, a.n, a.seed))
    for r in rows:
        r["prompt_ids"] = tok.apply_chat_template([{"role": "user", "content": r["question"].strip() + SUFFIX}],
                                                  add_generation_prompt=True, tokenize=True)
    longest = max(len(r["prompt_ids"]) for r in rows)
    slot = a.slot or -(-longest // 16) * 16
    if longest > slot:
        raise ValueError(f"the longest prompt has {longest} tokens > slot {slot}")
    os.makedirs(a.out_dir, exist_ok=True)
    name = f"{a.task}_{a.split}"
    shards = [rows[s::a.shards] for s in range(a.shards)] if a.shards > 1 else [rows]
    for s, part in enumerate(shards):
        path = os.path.join(a.out_dir, f"{name}.jsonl" if a.shards == 1 else f"{name}_s{s}.jsonl")
        with open(path, "w") as fh:
            for r in part:
                ids = [EOS_ID] * (slot - len(r["prompt_ids"])) + list(r["prompt_ids"])
                fh.write(json.dumps({"ids": ids, "id": r["id"], "source_index": r["source_index"], "gold": r["gold"],
                                     "question": r["question"]}) + "\n")
        print(path, len(part))
    with open(os.path.join(a.out_dir, f"{name}.meta.json"), "w") as fh:
        json.dump({"task": a.task, "split": a.split, "n": len(rows), "slot": slot, "longest_prompt": longest,
                   "suffix": SUFFIX, "pad_id": EOS_ID, "model": a.model, "seed": a.seed, "shards": a.shards,
                   "example": tok.decode(rows[0]["prompt_ids"])}, fh, indent=1)
    print(f"slot {slot} (longest prompt {longest})")


if __name__ == "__main__":
    main()
