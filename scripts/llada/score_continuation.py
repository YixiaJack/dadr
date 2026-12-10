"""Score one LLaDA continuation arm (docs/13) with the DiffuMamba protocol: GPT-2 Large Gen PPL, MAUVE against the
gold continuations, and rep-4 / distinct-4 / Self-BLEU-4 / unigram entropy on the GPT-2 tokens of the text (so the
numbers sit on the same scale as the DiffuMamba results).

  python scripts/llada/score_continuation.py --samples <arm>.samples.jsonl --prompts <cont prompts jsonl> \
      --prefix-len <slot> --out <arm>.score.json            # a decoded arm
  python scripts/llada/score_continuation.py --gold --prompts <cont prompts jsonl> --out gold.score.json

The continuation is cut at the first <|endoftext|> / <|eot_id|>. Per-row NLL sums and token counts are kept, so paired
Gen PPL ratios between arms can be computed later (mamba2pd.quality.paired_bootstrap).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics

EOS_IDS = (126081, 126348)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", default=None)
    p.add_argument("--gold", action="store_true", help="score the gold continuations of --prompts instead of samples")
    p.add_argument("--texts", default=None, help="score a texts file ({prompt_id, text}, e.g. ar_continuation.py) instead")
    p.add_argument("--prompts", required=True)
    p.add_argument("--prefix-len", type=int, default=0)
    p.add_argument("--model", default="GSAI-ML/LLaDA-8B-Base", help="tokenizer that decodes the samples")
    p.add_argument("--scorer", default="gpt2-large")
    p.add_argument("--no-mauve", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from mamba2pd.make_prompts import distinct_n, repetition_rate
    from mamba2pd.quality import Scorer, corpus_ppl, mauve_score, self_bleu, unigram_entropy

    prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
    gold_texts = [r["gold_text"] for r in prompts]
    rows, nfes, gen_tok = [], [], []
    if a.gold:
        texts, pids = gold_texts, list(range(len(prompts)))
    elif a.texts:
        texts, pids = [], []
        for line in open(a.texts):
            if line.strip():
                r = json.loads(line)
                texts.append(r["text"]); pids.append(int(r["prompt_id"]))
                gen_tok.append(int(r.get("n_tokens", 0)))
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
        texts, pids = [], []
        for line in open(a.samples):
            if not line.strip():
                continue
            s = json.loads(line)
            gen = s["ids"][a.prefix_len:]
            cut = next((k for k, t in enumerate(gen) if t in EOS_IDS), len(gen))
            texts.append(tok.decode(gen[:cut], skip_special_tokens=True))
            pids.append(int(s["prompt_id"]))
            nfes.append(int(s["nfe"]))
            gen_tok.append(cut)
    sc = Scorer(a.scorer)
    nll, ntok, feats = sc.score(texts, want_features=not (a.gold or a.no_mauve))
    if a.texts and not a.no_mauve and feats is None:
        feats = sc.score(texts, want_features=True)[2]
    seqs = [sc.tok(t)["input_ids"] for t in texts]
    out = {"n": len(texts), "gen_ppl": corpus_ppl(nll, ntok),
           "rep4": statistics.fmean(repetition_rate(q, 4) for q in seqs),
           "distinct4": statistics.fmean(distinct_n(q, 4) for q in seqs),
           "degenerate_rows": sum(1 for q in seqs if repetition_rate(q, 4) > 0.5),
           "self_bleu4": self_bleu(seqs), **unigram_entropy(seqs),
           "gpt2_tokens_mean": statistics.fmean(len(q) for q in seqs)}
    if nfes:
        out.update(mean_nfe=statistics.fmean(nfes), mean_gen_tokens=statistics.fmean(gen_tok))
    if feats is not None:
        _, _, gfeats = sc.score([gold_texts[i] for i in pids], want_features=True)
        out.update(mauve_score(feats, gfeats))
    out["rows"] = {"prompt_id": pids, "nll_sum": nll.tolist(), "n_tok": ntok.tolist()}
    out["examples"] = [{"prompt_id": pids[k], "text": texts[k][:1200]} for k in range(min(5, len(texts)))]
    tmp = "%s.tmp.%d" % (a.out, os.getpid())   # atomic: two shard items may score the same merge (scripts/llada/shards.py)
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, a.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "examples", "mauve_seeds")}))


if __name__ == "__main__":
    main()
