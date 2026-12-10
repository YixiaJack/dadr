"""Score LLaDA task samples (docs/13): GSM8K accuracy from mamba2pd.eval --dump-samples output.

  python scripts/llada/score_tasks.py --samples <arm>.samples.jsonl [more ...] --prompts <prompts jsonl> [more ...] \
      --prefix-len <slot> --out <arm>.score.json

The generation region is cut at the first <|endoftext|> / <|eot_id|>. The answer is the last \\boxed{...}; without one,
the number after the last "answer is"; otherwise the last number (lm-eval's flexible extract). Correct when it equals
the gold number. Several sample / prompt files (shards) are matched in order.
"""
from __future__ import annotations

import argparse
import json
import math
import re

EOS_IDS = (126081, 126348)
_NUM = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def last_boxed(text: str):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def to_number(s: str):
    if s is None:
        return None
    s = s.replace("\\!", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    m = re.search(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except (ValueError, ZeroDivisionError):
            return None
    nums = _NUM.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract(text: str):
    b = last_boxed(text)
    if b is not None:
        v = to_number(b)
        if v is not None:
            return v, "boxed"
    low = text.lower()
    i = low.rfind("answer is")
    if i >= 0:
        v = to_number(text[i:i + 80])
        if v is not None:
            return v, "answer_is"
    v = to_number(text)
    return v, ("last_number" if v is not None else "none")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--prefix-len", type=int, required=True)
    p.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if len(a.samples) != len(a.prompts):
        raise ValueError("one prompts file per samples file")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    items, kinds = [], {}
    for sp, pp in zip(a.samples, a.prompts):
        prompts = [json.loads(l) for l in open(pp) if l.strip()]
        for line in open(sp):
            if not line.strip():
                continue
            s = json.loads(line)
            pr = prompts[s["prompt_id"]]
            gen = s["ids"][a.prefix_len:]
            cut = next((k for k, t in enumerate(gen) if t in EOS_IDS), len(gen))
            text = tok.decode(gen[:cut], skip_special_tokens=True)
            v, kind = extract(text)
            gold = float(pr["gold"])
            ok = v is not None and math.isfinite(v) and abs(v - gold) < 1e-6 * max(1.0, abs(gold))
            kinds[kind] = kinds.get(kind, 0) + 1
            items.append({"file": sp, "id": pr["id"], "source_index": pr["source_index"], "nfe": s["nfe"], "gen_tokens": cut,
                          "pred": v, "gold": gold, "correct": bool(ok), "extract": kind, "text": text})
    n = len(items)
    acc = sum(i["correct"] for i in items) / max(n, 1)
    se = math.sqrt(acc * (1 - acc) / max(n, 1))
    out = {"n": n, "accuracy": acc, "se": se, "mean_nfe": sum(i["nfe"] for i in items) / max(n, 1),
           "mean_gen_tokens": sum(i["gen_tokens"] for i in items) / max(n, 1), "extract_kinds": kinds, "items": items}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "items"}))


if __name__ == "__main__":
    main()
