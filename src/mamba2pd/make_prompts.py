"""Build a prompt file for prefix-conditioned decoding (eval --prompts, collect --prompts,
the DAgger rounds): one jsonl row per prompt, {"id": int, "ids": [prefix token ids], "text": prefix text,
"source": name, "source_index": int}, plus a sidecar `<out>.meta.json` with the filter counts.

    python -m mamba2pd.make_prompts --out prompts.jsonl --n 1000 --prefix-len 256 --min-len 512 --source openwebtext-split
    python -m mamba2pd.make_prompts --out prompts.jsonl --source wikitext103
    python -m mamba2pd.make_prompts --out prompts.jsonl --source jsonl:texts.jsonl        # local {"text": ...} rows
    python -m mamba2pd.make_prompts --fake --fake-length 32 --out p.jsonl --n 8 --prefix-len 8   # synthetic rows

Sources. `openwebtext-split` is the split the repro used (docs/03: DiffMamba's `data=openwebtext-split`,
MDLM's `openwebtext-valid`, cached by scripts/repro/prep_owt_valid.sbatch as
`$DATA_DIR/openwebtext-valid_validation_bs1024_wrapped.dat`): the last 100k documents of the HF OpenWebText
train split (train[-100000:]). The checkpoints were trained on the whole train split (~0.55 epoch), so these
prefixes lie inside the base model's training data and are not unseen text for it; a prompt-id split of
this file (make_prompts.sbatch's train / held-out files) is still a valid split for the controller.
`wikitext103` is the experiments' default validation set. Both are read through DiffMamba's
dataloader.get_dataset with the same arguments the eval jobs use (wrap=True, block_size = --length), so a
block has exactly the format the model was trained on: [BOS] + 1022 tokens + [EOS], and a prompt is the
first --prefix-len tokens of a block. Only the tokenizer is needed, so the checkpoint is not loaded: the
Hydra config is composed as common.load_model composes it and dataloader.get_tokenizer is applied to it.
`jsonl:PATH` reads local {"text"} (or {"ids"}) rows and tokenizes them the same way. With --fake the rows
are the CPU fake model's own documents (tests/fakemodel.FakeDenoiser.target), unless the source is a jsonl.

Filters (counts in the sidecar). A candidate is dropped when it is shorter than --min-len tokens
(default 2 x prefix); when a document boundary (BOS/EOS id) falls inside its first --min-len tokens,
so that the prefix and at least min_len - prefix_len tokens of continuation belong to one document;
when the fraction of repeated 4-grams in the prefix exceeds --max-rep4 (0.3); or when the prefix's
distinct-2 ratio (distinct bigrams / bigrams) is below --min-distinct2 (0.5). Candidates are visited in
a seeded random order, so the file is reproducible and different seeds give disjoint-ish sets.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from mamba2pd.common import _register_resolvers, add_model_args, build_model, log, write_json

DATASETS = {"openwebtext-split": ("openwebtext-valid", "validation"), "wikitext103": ("wikitext103", "validation")}
GPT2_EOS = 50256
DROP_REASONS = ("short", "boundary", "repetition", "distinct2")


# --------------------------------------------------------------------------------------------------
# degeneracy statistics and the filter
# --------------------------------------------------------------------------------------------------
def _ngrams(ids: list[int], n: int) -> list[tuple[int, ...]]:
    return [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]


def repetition_rate(ids: list[int], n: int = 4) -> float:
    """Fraction of n-grams that repeat an earlier n-gram of the same sequence (0 = no repetition)."""
    grams = _ngrams(ids, n)
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def distinct_n(ids: list[int], n: int = 2) -> float:
    """Distinct n-grams divided by n-grams (1 = every n-gram distinct)."""
    grams = _ngrams(ids, n)
    if not grams:
        return 1.0
    return len(set(grams)) / len(grams)


@dataclass
class PromptFilter:
    prefix_len: int
    min_len: int
    max_rep4: float = 0.3
    min_distinct2: float = 0.5
    boundary_ids: frozenset = frozenset()

    def reject(self, ids: list[int]) -> Optional[str]:
        """The drop reason for a candidate token sequence, or None when it is kept."""
        if len(ids) < self.min_len:
            return "short"
        if self.boundary_ids and any(t in self.boundary_ids for t in ids[1 : self.min_len]):
            return "boundary"
        prefix = ids[: self.prefix_len]
        if repetition_rate(prefix, 4) > self.max_rep4:
            return "repetition"
        if distinct_n(prefix, 2) < self.min_distinct2:
            return "distinct2"
        return None


# --------------------------------------------------------------------------------------------------
# text codecs and candidate sources
# --------------------------------------------------------------------------------------------------
@dataclass
class Codec:
    """encode(text) -> ids, decode(ids) -> text, and the ids that separate documents."""
    name: str
    encode: Callable[[str], list]
    decode: Callable[[list], str]
    boundary_ids: frozenset


def fake_codec(handle) -> Codec:
    return Codec("fake", handle.encode, lambda ids: handle.decode([ids])[0], frozenset())


def gpt2_codec() -> Codec:
    """The GPT-2 tokenizer as src/diffumamba uses it (EOS separates documents, no BOS); no DiffMamba repo needed."""
    from diffumamba.config import DataConfig
    from diffumamba.data import build_tokenizer

    tok = build_tokenizer(DataConfig())
    return Codec("gpt2", lambda text: list(tok(text, add_special_tokens=False)["input_ids"]),
                 lambda ids: tok.decode(ids), frozenset({int(tok.eos_token_id)}))


def iter_bin(path: str, length: int, seed: int) -> Iterator[tuple[int, list]]:
    """Blocks of `length` tokens from a packed uint16 token stream (scripts/diffumamba/prep_dclm.py's
    val.bin: the DCLM shards held out from our DiffuMamba's training), in a seeded random order."""
    import numpy as np
    import torch

    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(tokens) // length
    order = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed))).tolist()
    for i in order:
        yield i, [int(v) for v in tokens[i * length : (i + 1) * length]]


def compose_config(repo: str, experiment: str, data_cache: str, batch_size: int):
    """The Hydra config of an experiment, composed as common.load_model composes it, without loading
    the checkpoint. Imports DiffMamba's modules from `repo` and chdirs there (its configs use ${cwd:});
    callers resolve their own paths to absolute first."""
    import hydra
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)
    _register_resolvers()
    with hydra.initialize_config_dir(version_base=None, config_dir=os.path.join(repo, "configs")):
        return hydra.compose(config_name="config", overrides=[
            f"+experiment={experiment}", "mode=ppl_eval", "wandb=null",
            f"data.cache_dir={data_cache}", f"loader.eval_batch_size={batch_size}",
        ])


def real_codec(args) -> tuple[Codec, object, object]:
    """(Codec over DiffMamba's tokenizer, the tokenizer object itself for get_dataset, the dataloader module)."""
    config = compose_config(args.repo, args.experiment, args.data_cache, args.batch_size)
    import dataloader  # noqa: E402  (from the DiffMamba repo, importable after compose_config)
    tok = dataloader.get_tokenizer(config)
    boundary = frozenset(int(t) for t in (tok.bos_token_id, tok.eos_token_id) if t is not None)
    codec = Codec(str(config.data.tokenizer_name_or_path), lambda text: list(tok(text)["input_ids"]),
                  lambda ids: tok.decode(ids), boundary)
    return codec, tok, dataloader


def iter_jsonl(path: str, encode: Callable[[str], list]) -> Iterator[tuple[int, list[int]]]:
    """(line index, ids) for every non-empty row of a jsonl of {"ids": [...]} or {"text": ...}."""
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            ids = d["ids"] if "ids" in d else encode(d["text"])
            yield i, [int(t) for t in ids]


def iter_dataset(ds, seed: int) -> Iterator[tuple[int, list[int]]]:
    """(row index, ids) over a DiffMamba dataset (rows carry `input_ids`) in a seeded random order."""
    import torch
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(int(seed))).tolist()
    for i in order:
        row = ds[i]["input_ids"]
        yield i, [int(t) for t in (row.tolist() if hasattr(row, "tolist") else row)]


def iter_fake(fk, max_rows: int) -> Iterator[tuple[int, list[int]]]:
    """(document id, ids) for the fake model's documents 0..max_rows-1 (target row r is document r)."""
    for r in range(max_rows):
        yield r, fk.target(1, offset=r)[0].tolist()


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    g = p.add_argument_group("prompts")
    g.add_argument("--out", required=True, help="output jsonl; the sidecar goes to <out minus .jsonl>.meta.json")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--prefix-len", type=int, default=256)
    g.add_argument("--min-len", type=int, default=None, help="minimum document length in tokens (default 2 x prefix)")
    g.add_argument("--source", default="openwebtext-split",
                   help="openwebtext-split | wikitext103 | jsonl:PATH | bin:PATH (packed GPT-2 token stream, e.g. "
                        "$DATA_DIR/dclm/val.bin, the held-out DCLM of our DiffuMamba)")
    g.add_argument("--max-rep4", type=float, default=0.3, help="drop prefixes whose repeated-4-gram fraction exceeds this")
    g.add_argument("--min-distinct2", type=float, default=0.5, help="drop prefixes whose distinct-2 ratio is below this")
    g.add_argument("--max-scan", type=int, default=None, help="candidates to examine at most (default 50 x n)")
    g.add_argument("--json", action="store_true", help="print only the JSON summary line on stdout")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_path = os.path.abspath(args.out)
    source = args.source
    if source.startswith("jsonl:"):
        source = "jsonl:" + os.path.abspath(source[len("jsonl:"):])
    elif source.startswith("bin:"):
        source = "bin:" + os.path.abspath(source[len("bin:"):])
    elif source not in DATASETS and source != "fake":
        raise ValueError(f"unknown --source {args.source!r}: {' | '.join(DATASETS)} | jsonl:PATH | bin:PATH | fake (with --fake)")
    if source == "fake" and not args.fake:
        raise ValueError("--source fake needs --fake")
    notes: list[str] = []
    prefix_len = int(args.prefix_len)
    max_scan = int(args.max_scan) if args.max_scan is not None else 50 * int(args.n)

    if args.fake:
        handle = build_model(args, want_aux=False)
        codec = fake_codec(handle)
        if prefix_len >= handle.length:
            prefix_len = max(1, handle.length // 4)
            notes.append(f"--prefix-len {args.prefix_len} >= fake length {handle.length}: using {prefix_len}")
        min_len = int(args.min_len) if args.min_len is not None else 2 * prefix_len
        if min_len > handle.length:
            notes.append(f"--min-len {min_len} > fake length {handle.length}: using {handle.length}")
            min_len = handle.length
        if source.startswith("jsonl:"):
            candidates = iter_jsonl(source[len("jsonl:"):], codec.encode)
        elif source.startswith("bin:"):
            candidates = iter_bin(source[len("bin:"):], int(handle.length), args.seed)
        else:
            if source != "fake":
                notes.append(f"--fake: synthetic documents instead of {source}")
                source = "fake"
            candidates = iter_fake(handle.fake, max_scan)
    elif source.startswith("bin:"):
        # pre-tokenized held-out blocks: only the GPT-2 tokenizer is needed, no checkpoint and no DiffMamba repo
        codec = gpt2_codec()
        min_len = int(args.min_len) if args.min_len is not None else 2 * prefix_len
        candidates = iter_bin(source[len("bin:"):], int(args.length), args.seed)
        log(f"{source}: blocks of {args.length} GPT-2 tokens in seeded random order")
    else:
        codec, tokenizer, dataloader = real_codec(args)
        min_len = int(args.min_len) if args.min_len is not None else 2 * prefix_len
        if source.startswith("jsonl:"):
            candidates = iter_jsonl(source[len("jsonl:"):], codec.encode)
        else:
            name, mode = DATASETS[source]
            ds = dataloader.get_dataset(name, tokenizer, wrap=True, mode=mode, cache_dir=args.data_cache,
                                        block_size=int(args.length), streaming=False)
            log(f"{source}: {len(ds)} blocks of {args.length} tokens from {args.data_cache}")
            candidates = iter_dataset(ds, args.seed)
    if min_len < prefix_len:
        raise ValueError(f"--min-len {min_len} must be >= --prefix-len {prefix_len}")
    flt = PromptFilter(prefix_len=prefix_len, min_len=min_len, max_rep4=float(args.max_rep4),
                       min_distinct2=float(args.min_distinct2), boundary_ids=codec.boundary_ids)

    counts = {"scanned": 0, "kept": 0, **{f"dropped_{r}": 0 for r in DROP_REASONS}}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for idx, ids in candidates:
            if counts["kept"] >= int(args.n) or counts["scanned"] >= max_scan:
                break
            counts["scanned"] += 1
            reason = flt.reject(ids)
            if reason is not None:
                counts[f"dropped_{reason}"] += 1
                continue
            prefix = ids[:prefix_len]
            row = {"id": counts["kept"], "ids": prefix, "text": codec.decode(prefix), "source": source, "source_index": int(idx)}
            f.write(json.dumps(row) + "\n")
            counts["kept"] += 1
            if counts["kept"] % 200 == 0:
                log(f"{counts['kept']}/{args.n} kept after {counts['scanned']} candidates")
    if counts["kept"] < int(args.n):
        notes.append(f"only {counts['kept']} of {args.n} prompts found after {counts['scanned']} candidates")
    meta = {
        "out": out_path, "source": source, "n_requested": int(args.n), "n_written": counts["kept"], "counts": counts,
        "prefix_len": prefix_len, "min_len": min_len, "max_rep4": float(args.max_rep4), "min_distinct2": float(args.min_distinct2),
        "seed": int(args.seed), "tokenizer": codec.name,
        "experiment": "fake" if args.fake else ("gpt2-bin" if source.startswith("bin:") else args.experiment),
        "boundary_ids": sorted(codec.boundary_ids), "notes": notes, "seconds": round(time.time() - t0, 1),
        "args": {k: v for k, v in vars(args).items()},
    }
    stem = out_path[: -len(".jsonl")] if out_path.endswith(".jsonl") else out_path
    meta_path = stem + ".meta.json"
    write_json(meta_path, meta)
    summary = {"out": out_path, "meta": meta_path, "source": source, "n_written": counts["kept"], "counts": counts,
               "prefix_len": prefix_len, "min_len": min_len, "notes": notes, "seconds": meta["seconds"]}
    if not args.json:
        log(json.dumps(meta, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
