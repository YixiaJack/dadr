"""Open-text continuation prompts for LLaDA-8B-Base (docs/13): the DiffuMamba protocol (256-token DCLM prefix, 768-token
continuation) moved to LLaDA's tokenizer.

  python scripts/llada/make_continuation_prompts.py --src $EVAL_DIR/prompts/dclm_eval1000_p256.jsonl --n 500 \
      --name cont_dev --out-dir $EVAL_DIR/llada/prompts

Each source row (from mamba2pd.make_prompts) holds the GPT-2 ids of a 256-token prefix, its text, and the position of its
1,024-token block in a packed GPT-2 token stream. The prefix TEXT is re-encoded with LLaDA's tokenizer (BOS included)
and left-padded with <|endoftext|> to one slot (the adapter hides the padding); the gold continuation is the text of the
block's remaining 768 GPT-2 tokens, the reference for MAUVE and the gold Gen PPL.
Rows: {"ids", "id", "source", "source_index", "prompt_text", "gold_text"}.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

EOS_ID = 126081


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="GSAI-ML/LLaDA-8B-Base")
    p.add_argument("--gpt2", default="gpt2-large", help="tokenizer of the source stream")
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--prefix", type=int, default=256)
    p.add_argument("--slot", type=int, default=0, help="prompt slot (0: the longest prompt rounded up to 16)")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    g2 = AutoTokenizer.from_pretrained(a.gpt2)
    src = [json.loads(l) for l in open(a.src) if l.strip()][a.offset:a.offset + a.n]
    streams, rows = {}, []
    for r in src:
        path = str(r["source"])[len("bin:"):]
        if path not in streams:
            streams[path] = np.memmap(path, dtype=np.uint16, mode="r")
        i = int(r["source_index"])
        block = np.array(streams[path][i * a.block:(i + 1) * a.block], dtype=np.int64).tolist()
        if block[:a.prefix] != list(r["ids"][:a.prefix]):
            raise ValueError(f"row {r['id']}: block {i} does not start with the prompt ids")
        prompt_text = g2.decode(block[:a.prefix])
        gold_text = g2.decode(block[a.prefix:])
        ids = tok(prompt_text)["input_ids"]
        rows.append({"id": len(rows), "src_id": r.get("id"), "source": r["source"], "source_index": i,
                     "prompt_ids": ids, "prompt_text": prompt_text, "gold_text": gold_text})
    longest = max(len(r["prompt_ids"]) for r in rows)
    slot = a.slot or -(-longest // 16) * 16
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"{a.name}.jsonl"), "w") as fh:
        for r in rows:
            pid = r.pop("prompt_ids")
            fh.write(json.dumps({"ids": [EOS_ID] * (slot - len(pid)) + pid, **r}) + "\n")
    with open(os.path.join(a.out_dir, f"{a.name}.meta.json"), "w") as fh:
        json.dump({"task": "continuation", "n": len(rows), "slot": slot, "longest_prompt": longest, "gen_len": a.block - a.prefix,
                   "model": a.model, "src": a.src, "offset": a.offset, "pad_id": EOS_ID}, fh, indent=1)
    print(f"{a.name}: {len(rows)} rows, slot {slot} (longest prompt {longest})")


if __name__ == "__main__":
    main()
