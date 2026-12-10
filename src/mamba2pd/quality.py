"""Sample-quality statistics beyond the corpus Gen PPL that mamba2pd.eval prints: per-prompt Gen PPL under GPT-2 Large,
paired comparisons against a reference arm (bootstrap over prompts, sign test), MAUVE against the real continuations,
and mean +- sd over seeds. Reads the *.samples.jsonl files that `mamba2pd.eval --dump-samples` writes (and the arm's
summary *.json next to it for NFE / seconds / tokens per second).

    python -m mamba2pd.quality --dirs bench/run_s0 bench/run_s1 bench/run_s2 --ref fixed_p8 --gold gold \
        --arms fixed_p8 fixed_p14 ctrl_lp0.2 thr0.7 --prefix-len 256 --mauve --out quality.json

Every dir must hold the same prompts in the same order (one seed per dir). The continuation of a row is its tokens after
--prefix-len, decoded and re-tokenized by the scorer exactly as eval's gen_ppl_cont does (first EOS scored, the rest
ignored), so the per-prompt numbers aggregate back to eval's corpus value. MAUVE (Pillutla et al. 2021, the
`mauve-text` package) compares GPT-2 Large final-layer features of the last token of each continuation with the same
features of the real continuations (the --gold arm, eval --gold); with n samples it uses n/10 clusters, so 200 rows give
a noisy number (+-0.05 between k-means seeds is common) and 1,000 rows are the minimum for a claim; it is averaged over
--mauve-seeds clusterings here.

--mauve-ref ARM [ARM ...] also scores every arm against the samples of a reference DECODER (e.g. rand_p1, one position per
step in random order: the model's own distribution) instead of the real text: "does the faster decoder produce the same
distribution as the slow one". The reference arm against itself across seeds (same prompts, independent draws, every
ordered pair of dirs) is the ceiling such a number can reach (`mauve_ref_ceiling`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from typing import Optional

import torch

from mamba2pd.make_prompts import distinct_n, repetition_rate


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ loading
def load_rows(path: str) -> list[dict]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows.sort(key=lambda r: (r.get("prompt_id") if r.get("prompt_id") is not None else r["id"], r["id"]))
    return rows


def load_summary(samples_path: str) -> dict:
    """The eval CLI summary next to `<arm>.samples.jsonl` (`<arm>.json`), or {}."""
    path = samples_path[: -len(".samples.jsonl")] + ".json"
    if not os.path.exists(path):
        return {}
    for line in reversed(open(path).read().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


# ------------------------------------------------------------------------------------------------ scoring
def nll_terms(logits: torch.Tensor, ids: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token NLL [B, T-1] and weights: every non-EOS token plus the first EOS (eval's Gen PPL convention)."""
    nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(-1, -2).float(), ids[:, 1:], reduction="none")
    first_eos = (ids == eos_id).cumsum(-1) == 1
    weight = (first_eos[:, 1:] | (ids != eos_id)[:, 1:]).float()
    return nll, weight


class Scorer:
    """GPT-2 Large (by default): per-text summed NLL and token count, and MAUVE features (final layer, last token)."""

    def __init__(self, name: str = "gpt2-large", device: str = "cuda", batch_size: int = 8, max_length: int = 1024,
                 model=None, tokenizer=None):
        self.name, self.device, self.bs, self.max_length = name, device, int(batch_size), int(max_length)
        self.model, self.tok = model, tokenizer

    def _load(self):
        if self.model is not None:
            return
        import transformers
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.tok = transformers.AutoTokenizer.from_pretrained(self.name)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(self.name).eval().to(self.device)

    @torch.no_grad()
    def score(self, texts: list[str], want_features: bool = False):
        """(nll_sum [n], n_tokens [n], features [n, d] or None)."""
        self._load()
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        nll_sum, n_tok, feats = [], [], []
        for s in range(0, len(texts), self.bs):
            enc = self.tok(texts[s : s + self.bs], return_tensors="pt", truncation=True, padding=True,
                           max_length=self.max_length, return_token_type_ids=False, return_attention_mask=True)
            ids, att = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            out = self.model(ids, attention_mask=att, output_hidden_states=want_features)
            nll, w = nll_terms(out.logits, ids, int(self.tok.eos_token_id))
            w = w * att[:, 1:].float()                       # padding is never scored
            nll_sum.append((nll * w).sum(-1).cpu())
            n_tok.append(w.sum(-1).cpu())
            if want_features:
                last = att.sum(-1) - 1                       # the last real token of each text
                h = out.hidden_states[-1]
                feats.append(h[torch.arange(h.shape[0], device=h.device), last].float().cpu())
        nll_sum, n_tok = torch.cat(nll_sum), torch.cat(n_tok)
        return nll_sum, n_tok, (torch.cat(feats) if want_features else None)


def continuation_texts(rows: list[dict], prefix_len: int, decode) -> list[str]:
    return [decode(r["ids"][prefix_len:]) for r in rows]


# ------------------------------------------------------------------------------------------------ statistics
def corpus_ppl(nll_sum: torch.Tensor, n_tok: torch.Tensor) -> float:
    return float(math.exp(float(nll_sum.sum()) / max(float(n_tok.sum()), 1.0)))


def sign_test_p(k: int, m: int) -> float:
    """Two-sided sign test P(X <= k) * 2 for X ~ Binomial(m, 1/2), computed in log space (m can be thousands of
    (seed, prompt) pairs, where 2**m overflows a float)."""
    if m <= 0:
        return 1.0
    logs = [math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * math.log(2.0) for i in range(k + 1)]
    top = max(logs)
    return min(1.0, 2.0 * math.exp(top) * sum(math.exp(v - top) for v in logs))


def paired_bootstrap(a_nll, a_n, b_nll, b_n, n_boot: int = 2000, seed: int = 0) -> dict:
    """Corpus Gen PPL ratio a / b with a 95% bootstrap CI over prompts (rows are paired by index; with several seeds
    the caller concatenates per-seed rows and passes `cluster` ids through `clusters`), plus the per-prompt win rate
    (share of prompts whose per-token NLL is lower in a) and a two-sided sign-test p-value."""
    a_nll, a_n, b_nll, b_n = (t.double() for t in (a_nll, a_n, b_nll, b_n))
    n = a_nll.numel()
    log_ratio = math.log(corpus_ppl(a_nll, a_n)) - math.log(corpus_ppl(b_nll, b_n))
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_boot), n), generator=g)
    la = a_nll[idx].sum(1) / a_n[idx].sum(1).clamp_min(1.0)
    lb = b_nll[idx].sum(1) / b_n[idx].sum(1).clamp_min(1.0)
    diffs = (la - lb).sort().values
    lo, hi = float(diffs[int(0.025 * n_boot)]), float(diffs[min(int(0.975 * n_boot), n_boot - 1)])
    per_a, per_b = a_nll / a_n.clamp_min(1.0), b_nll / b_n.clamp_min(1.0)
    wins, losses = int((per_a < per_b).sum()), int((per_a > per_b).sum())
    k, m = min(wins, losses), wins + losses
    p_sign = sign_test_p(k, m)
    return {"ppl_ratio": math.exp(log_ratio), "ppl_ratio_ci95": [math.exp(lo), math.exp(hi)],
            "win_rate": wins / max(n, 1), "sign_test_p": p_sign, "n_pairs": n}


def mauve_score(p_feats: torch.Tensor, q_feats: torch.Tensor, seeds=(1, 2, 3, 4, 5)) -> dict:
    import mauve   # mauve-text (+ faiss, scikit-learn); on Torch: PYTHONPATH=$SCRATCH/pylib
    vals = [float(mauve.compute_mauve(p_features=p_feats.numpy(), q_features=q_feats.numpy(), verbose=False, seed=int(s)).mauve)
            for s in seeds]
    return {"mauve": statistics.fmean(vals), "mauve_sd_kmeans": statistics.pstdev(vals), "mauve_seeds": vals}


def _eos_cut(ids: list, eos_id: Optional[int]) -> list:
    if eos_id is None:
        return ids
    return ids[: ids.index(eos_id)] if eos_id in ids else ids


def unigram_entropy(seqs: list[list]) -> dict:
    """Mean per-sample unigram entropy of the continuation tokens (nats; low = a sample repeats few tokens) and the
    entropy of the pooled token distribution of all samples (low = the samples share a small vocabulary)."""
    from collections import Counter
    per = []
    pool: Counter = Counter()
    for q in seqs:
        c = Counter(q)
        n = sum(c.values())
        if n:
            per.append(-sum(v / n * math.log(v / n) for v in c.values()))
        pool.update(c)
    tot = sum(pool.values())
    corpus = -sum(v / tot * math.log(v / tot) for v in pool.values()) if tot else float("nan")
    return {"entropy_sample": statistics.fmean(per) if per else float("nan"), "entropy_corpus": corpus}


def self_bleu(seqs: list[list], max_n: int = 4, max_hyp: Optional[int] = 500, seed: int = 0) -> float:
    """Self-BLEU (Zhu et al. 2018, Texygen): BLEU-4 of each sample against ALL the other samples as references,
    averaged; 1 = the samples are copies of each other, ~0 = no shared n-grams. Multi-reference clipping uses, for every
    n-gram, the largest count in any OTHER sample (the second-largest when the hypothesis itself holds the maximum),
    so it is exact without the O(N^2) loop. Brevity penalty against the closest reference length; uniform weights;
    a zero n-gram match counts as 0.1 (NLTK SmoothingFunction method 1). `max_hyp` caps the number of hypotheses scored."""
    from collections import Counter, defaultdict
    N = len(seqs)
    if N < 2:
        return float("nan")
    counts = [[Counter(tuple(q[i : i + n]) for i in range(len(q) - n + 1)) for n in range(1, max_n + 1)] for q in seqs]
    best = [defaultdict(lambda: [0, -1, 0]) for _ in range(max_n)]   # n-gram -> [max, argmax sample, second max]
    for j, cs in enumerate(counts):
        for n in range(max_n):
            for g, v in cs[n].items():
                b = best[n][g]
                if v > b[0]:
                    b[2], b[0], b[1] = b[0], v, j
                elif v > b[2]:
                    b[2] = v
    lens = sorted(len(q) for q in seqs)
    hyps = list(range(N))
    if max_hyp is not None and N > max_hyp:
        rng = random.Random(seed)
        hyps = rng.sample(hyps, max_hyp)
    scores = []
    import bisect
    for i in hyps:
        logp = 0.0
        for n in range(max_n):
            tot = sum(counts[i][n].values())
            match = 0
            for g, v in counts[i][n].items():
                b = best[n][g]
                ref_max = b[2] if b[1] == i else b[0]
                match += min(v, ref_max)
            logp += math.log((match if match > 0 else 0.1) / max(tot, 1)) / max_n   # NLTK smoothing method 1 (eps 0.1)
        h = len(seqs[i])
        k = bisect.bisect_left(lens, h)
        cands = [lens[x] for x in (k - 1, k) if 0 <= x < len(lens)]
        r = min(cands, key=lambda L: (abs(L - h), L)) if cands else h
        bp = 1.0 if h >= r or h == 0 else math.exp(1 - r / h)
        scores.append(bp * math.exp(logp))
    return statistics.fmean(scores)


def text_stats(rows: list[dict], prefix_len: int) -> dict:
    r4 = [repetition_rate(r["ids"][prefix_len:], 4) for r in rows]
    d4 = [distinct_n(r["ids"][prefix_len:], 4) for r in rows]
    return {"rep4": statistics.fmean(r4), "distinct4": statistics.fmean(d4), "degenerate_rows": sum(1 for x in r4 if x > 0.5),
            "rep4_rows": r4}


def mean_sd(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": statistics.fmean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}


# ------------------------------------------------------------------------------------------------ main
def run(dirs: list[str], arms: list[str], ref: str, gold: Optional[str], prefix_len: int, scorer: Scorer,
        want_mauve: bool, n_boot: int, mauve_seeds, mauve_refs=()) -> dict:
    mauve_refs = [m for m in (mauve_refs or []) if m]
    per_dir: dict = {}
    for d in dirs:
        res: dict = {}
        cache: dict = {}
        names = list(dict.fromkeys(([gold] if gold else []) + [ref] + arms + mauve_refs))
        for name in names:
            path = os.path.join(d, f"{name}.samples.jsonl")
            if not os.path.exists(path):
                log(f"[{d}] {name}: no samples, skipped")
                continue
            rows = load_rows(path)
            texts = continuation_texts(rows, prefix_len, lambda ids: scorer.tok.decode(ids) if scorer.tok else None) \
                if scorer.tok is not None else None
            if texts is None:
                scorer._load()
                texts = continuation_texts(rows, prefix_len, lambda ids: scorer.tok.decode(ids))
            nll, n, feats = scorer.score(texts, want_features=want_mauve)
            cache[name] = (rows, nll, n, feats)
            summ = load_summary(path)
            ts = text_stats(rows, prefix_len)
            eos = getattr(scorer.tok, "eos_token_id", None)
            conts = [_eos_cut(list(r["ids"][prefix_len:]), eos) for r in rows]
            div = unigram_entropy(conts)
            div["self_bleu4"] = self_bleu(conts)
            res[name] = {"n": len(rows), "gen_ppl_cont": corpus_ppl(nll, n), "rep4": ts["rep4"], "distinct4": ts["distinct4"],
                         "degenerate_rows": ts["degenerate_rows"], **div,
                         "nfe_mean": summ.get("nfe_mean"), "forwards": summ.get("forwards"),
                         "sample_seconds": summ.get("sample_seconds"), "tok_per_s": summ.get("gen_tokens_per_s"),
                         "eval_gen_ppl_cont": summ.get("gen_ppl_cont")}
            log(f"[{os.path.basename(d.rstrip('/'))}] {name}: gen_ppl_cont {res[name]['gen_ppl_cont']:.2f} "
                f"(eval {summ.get('gen_ppl_cont')}) rep4 {ts['rep4']:.3f} degenerate {ts['degenerate_rows']}")
        if ref in cache:
            r_rows, r_nll, r_n, _ = cache[ref]
            for name, (rows, nll, n, _f) in cache.items():
                if name in (ref, gold):
                    continue
                if [r.get("prompt_id") for r in rows] != [r.get("prompt_id") for r in r_rows]:
                    log(f"[{d}] {name}: prompts not aligned with {ref}; no paired test")
                    continue
                res[name]["vs_ref"] = paired_bootstrap(nll, n, r_nll, r_n, n_boot=n_boot)
        if want_mauve and gold in cache:
            g_feats = cache[gold][3]
            for name, (_rows, _nll, _n, feats) in cache.items():
                if name == gold:
                    continue
                res[name].update(mauve_score(g_feats, feats, mauve_seeds))
                log(f"[{os.path.basename(d.rstrip('/'))}] {name}: MAUVE {res[name]['mauve']:.3f} (+-{res[name]['mauve_sd_kmeans']:.3f} over k-means seeds)")
        for mr in (mauve_refs if want_mauve else []):
            if mr not in cache:
                log(f"[{d}] MAUVE reference {mr}: no samples, skipped")
                continue
            r_feats = cache[mr][3]
            for name, (_rows, _nll, _n, feats) in cache.items():
                if name in (gold, mr):
                    continue
                res[name][f"mauve_vs_{mr}"] = mauve_score(r_feats, feats, mauve_seeds)["mauve"]
                log(f"[{os.path.basename(d.rstrip('/'))}] {name}: MAUVE vs {mr} {res[name][f'mauve_vs_{mr}']:.3f}")
        per_dir[d] = {"arms": res, "_cache": cache}

    # the ceiling of a MAUVE-vs-reference number: the reference decoder against itself on the same prompts with other
    # sampling seeds (every ordered pair of dirs), i.e. two independent sample sets of one distribution
    ceiling: dict = {}
    for mr in (mauve_refs if want_mauve else []):
        vals, pairs = [], []
        for a in dirs:
            for b in dirs:
                ca, cb = per_dir[a]["_cache"].get(mr), per_dir[b]["_cache"].get(mr)
                if a == b or ca is None or cb is None:
                    continue
                vals.append(mauve_score(ca[3], cb[3], mauve_seeds)["mauve"])
                pairs.append([os.path.basename(a.rstrip("/")), os.path.basename(b.rstrip("/"))])
        ceiling[mr] = {**mean_sd(vals), "values": vals, "pairs": pairs}
        if vals:
            log(f"MAUVE ceiling of {mr} against itself across seeds: {ceiling[mr]['mean']:.3f} (n {len(vals)})")

    # pooled over seeds: mean +- sd of each number, and a paired bootstrap on all (seed, prompt) pairs
    agg: dict = {}
    keys = ("gen_ppl_cont", "rep4", "distinct4", "mauve", "nfe_mean", "forwards", "sample_seconds", "tok_per_s", "entropy_sample",
            "entropy_corpus", "self_bleu4") + tuple(f"mauve_vs_{mr}" for mr in mauve_refs)
    for name in dict.fromkeys(arms + [ref] + mauve_refs + ([gold] if gold else [])):
        vals = [per_dir[d]["arms"].get(name) for d in dirs if per_dir[d]["arms"].get(name)]
        if not vals:
            continue
        agg[name] = {k: mean_sd([v.get(k) for v in vals]) for k in keys}
        if name not in (ref, gold):
            pairs = [(per_dir[d]["_cache"][name], per_dir[d]["_cache"][ref]) for d in dirs
                     if name in per_dir[d]["_cache"] and ref in per_dir[d]["_cache"]]
            if pairs:
                cat = lambda i, j: torch.cat([p[i][j] for p in pairs])
                agg[name]["vs_ref_pooled"] = paired_bootstrap(cat(0, 1), cat(0, 2), cat(1, 1), cat(1, 2), n_boot=n_boot)
    for d in dirs:
        per_dir[d].pop("_cache")
        for v in per_dir[d]["arms"].values():
            v.pop("rep4_rows", None)
    return {"dirs": dirs, "ref": ref, "gold": gold, "prefix_len": prefix_len, "scorer": scorer.name, "mauve_refs": mauve_refs,
            "mauve_ref_ceiling": ceiling, "per_dir": {d: per_dir[d]["arms"] for d in dirs}, "pooled": agg}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirs", nargs="+", required=True, help="one benchmark output dir per seed (same prompts, same order)")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--ref", default="fixed_p8", help="reference arm of the paired tests")
    p.add_argument("--gold", default="gold", help="arm holding the real continuations (eval --gold); '' = none")
    p.add_argument("--prefix-len", type=int, default=256)
    p.add_argument("--scorer", default="gpt2-large")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--mauve", action="store_true")
    p.add_argument("--mauve-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--mauve-ref", nargs="*", default=[],
                   help="reference decoder arm(s): also MAUVE of every arm against their samples, plus their ceiling across seeds")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", default="", help="write the full JSON here (the table goes to stdout)")
    args = p.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = Scorer(args.scorer, device=dev, batch_size=args.batch_size)
    scorer._load()
    out = run(args.dirs, args.arms, args.ref, args.gold or None, args.prefix_len, scorer, args.mauve, args.n_boot, args.mauve_seeds,
              args.mauve_ref)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    fmt = lambda m, nd=2: "NA" if m.get("mean") is None else (f"{m['mean']:.{nd}f}" + (f"±{m['sd']:.{nd}f}" if m["n"] > 1 else ""))
    print(f"{'arm':<16} {'seeds':>5} {'NFE':>12} {'tok/s':>14} {'GenPPL cont':>14} {'vs ref (95% CI)':>24} {'win':>5} {'MAUVE':>13} "
          f"{'rep4':>12} {'entropy':>12} {'self-BLEU':>12}")
    for name, a in out["pooled"].items():
        v = a.get("vs_ref_pooled")
        vs = f"{v['ppl_ratio']:.3f} [{v['ppl_ratio_ci95'][0]:.3f},{v['ppl_ratio_ci95'][1]:.3f}]" if v else "(ref)"
        win = f"{v['win_rate']:.2f}" if v else ""
        print(f"{name:<16} {a['gen_ppl_cont']['n']:>5} {fmt(a['nfe_mean'], 1):>12} {fmt(a['tok_per_s'], 0):>14} {fmt(a['gen_ppl_cont']):>14} "
              f"{vs:>24} {win:>5} {fmt(a['mauve'], 3):>13} {fmt(a['rep4'], 3):>12} {fmt(a['entropy_sample'], 3):>12} "
              f"{fmt(a['self_bleu4'], 3):>12}")
    for mr in out["mauve_refs"]:
        c = out["mauve_ref_ceiling"].get(mr) or {}
        print(f"\nMAUVE against the {mr} decoder (ceiling, {mr} against itself across seeds: {fmt(c, 3) if c else 'NA'})")
        for name, a in out["pooled"].items():
            if f"mauve_vs_{mr}" in a and a[f"mauve_vs_{mr}"].get("mean") is not None:
                print(f"  {name:<20} {fmt(a[f'mauve_vs_{mr}'], 3):>13}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
