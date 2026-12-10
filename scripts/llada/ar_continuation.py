"""Autoregressive reference for the continuation task (docs/13, 2026-12-02 coherence round): an AR base model of similar
size continues the same prefixes, so the gap of the diffusion decoders to the real text can be split into what an 8B
model of either kind misses and what diffusion decoding adds.

  python scripts/llada/ar_continuation.py --model Qwen/Qwen2.5-7B --prompts $LLADA_PROMPTS/cont_dev.jsonl \
      --out $LLADA_ROOT/cont_dev/qwen7b.texts.jsonl [--temperature 0.9 --top-p 0.9 --max-new 768]

Input text = the prompt's `prompt_text` (the decoded 256-token DCLM prefix); sampling as the diffusion baselines
(T 0.9, top-p 0.9); generation stops at the model's end-of-text or after --max-new tokens. Output rows
{"prompt_id", "text", "n_tokens"}; scripts/llada/score_continuation.py --texts and score_coherence.py read them.
"""
from __future__ import annotations

import argparse
import json
import os


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B")
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-new", type=int, default=768)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=0)
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # no device_map: it needs `accelerate`, which the cluster env does not have (2026-12-03 failures)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
    if a.n:
        prompts = prompts[: a.n]
    done = set()
    if os.path.exists(a.out):                        # resume: keep finished rows
        done = {json.loads(l)["prompt_id"] for l in open(a.out) if l.strip()}
    todo = [i for i in range(len(prompts)) if i not in done]
    with open(a.out, "a") as fh, torch.no_grad():
        for s0 in range(0, len(todo), a.batch):
            ids = todo[s0:s0 + a.batch]
            enc = tok([prompts[i]["prompt_text"] for i in ids], return_tensors="pt", padding=True).to(dev)
            out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=0,
                                 max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
            for k, i in enumerate(ids):
                gen = out[k, enc["input_ids"].shape[1]:].tolist()
                if tok.eos_token_id in gen:
                    gen = gen[: gen.index(tok.eos_token_id)]
                fh.write(json.dumps({"prompt_id": i, "text": tok.decode(gen, skip_special_tokens=True),
                                     "n_tokens": len(gen)}) + "\n")
            fh.flush()
            print(f"{s0 + len(ids)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
