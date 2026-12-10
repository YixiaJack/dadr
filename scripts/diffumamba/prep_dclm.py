#!/usr/bin/env python3
"""Pre-tokenize DCLM-baseline-1.0 into the packed uint16 stream the training job reads.

    python scripts/diffumamba/prep_dclm.py --out $DATA_DIR/dclm --target-tokens 26e9 --val-files 3 --procs 32

Whole shard files (`global-shard_*/local-shard_*/shard_*.jsonl.zst`, ~140-240 MB each, ~150M tokens)
are drawn in a seeded random order from the pinned dataset revision. Each worker downloads one file,
decodes it, shuffles its documents, tokenizes them with the GPT-2 tokenizer and writes
`<file>.bin` = uint16 ids with EOS (50256) appended after every document (no BOS) — the same
packing as the streaming loader in src/diffumamba/data.py. The first `--val-files` files go ONLY to
`val.bin` (their first `--val-blocks` blocks); the rest are concatenated into `train.bin` until
`--target-tokens` is reached. `manifest.json` records every file, its token count and the revision,
so the split is reproducible and auditable. Re-running skips finished files.

The paper: DCLM, GPT-2 tokenizer, context 1024, 25B tokens at global batch 512 = 47,684 steps.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DATASET = "mlfoundations/dclm-baseline-1.0"
REVISION = "a3b142c183aebe5af344955ae20836eb34dcf69b"  # main on 2024-07-22, pinned
EOS = 50256
DTYPE = np.uint16


def list_shards(revision: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=revision)
    return sorted(f for f in files if f.endswith(".jsonl.zst"))


def tokenize_file(args: tuple[str, str, str, int]) -> dict:
    """Download one shard, tokenize it, write <out>/<name>.bin, return its manifest entry (3 attempts)."""
    for attempt in range(3):
        try:
            return _tokenize_file(args)
        except Exception as exc:  # a transient Hub/network error must not abort the 32-worker job
            if attempt == 2:
                raise
            print(f"retry {attempt + 1} for {args[0]}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("unreachable")


def _tokenize_file(args: tuple[str, str, str, int]) -> dict:
    rel, out_dir, revision, seed = args
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import zstandard
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    name = rel.replace("/", "__").replace(".jsonl.zst", "")
    bin_path = Path(out_dir) / "shards" / f"{name}.bin"
    meta_path = bin_path.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    t0 = time.time()
    local = hf_hub_download(DATASET, rel, repo_type="dataset", revision=revision)
    docs: list[str] = []
    with open(local, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                docs.append(json.loads(line)["text"])
    random.Random(seed).shuffle(docs)
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    assert tok.eos_token_id == EOS
    tok.model_max_length = 1 << 30  # documents are packed afterwards; silence the >1024 warning per batch
    n_tokens = 0
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bin_path.with_suffix(".bin.tmp")
    with open(tmp, "wb") as out:
        for start in range(0, len(docs), 512):
            ids = tok(docs[start : start + 512], add_special_tokens=False)["input_ids"]
            chunk = np.concatenate([np.asarray(x + [EOS], dtype=DTYPE) for x in ids])
            assert chunk.max() < 50257
            out.write(chunk.tobytes())
            n_tokens += len(chunk)
    tmp.replace(bin_path)
    # hf_hub_download returns a symlink into the cache's blobs/; drop both so 40 GB do not pile up on scratch
    for victim in {os.path.realpath(local), local}:
        try:
            os.remove(victim)
        except OSError:
            pass
    entry = {"file": rel, "bin": str(bin_path), "documents": len(docs), "tokens": n_tokens, "seconds": round(time.time() - t0, 1)}
    meta_path.write_text(json.dumps(entry))
    return entry


def concatenate(entries: list[dict], target: int, out_path: Path) -> tuple[int, list[dict]]:
    used, total = [], 0
    with open(out_path, "wb") as out:
        for e in entries:
            if total >= target:
                break
            with open(e["bin"], "rb") as fh:
                while chunk := fh.read(1 << 26):
                    out.write(chunk)
            total += e["tokens"]
            used.append(e)
    return total, used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-tokens", type=float, default=26e9, help="train.bin size; 25B are consumed, keep slack")
    ap.add_argument("--val-files", type=int, default=3, help="held-out shard files (never in train)")
    ap.add_argument("--val-blocks", type=int, default=16384, help="1024-token blocks kept in val.bin")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--max-files", type=int, default=0, help="cap the shard list (smoke tests)")
    ap.add_argument("--shards", default=None, help="text file with shard names to use instead of the Hub listing")
    ap.add_argument("--sequence-length", type=int, default=1024)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.shards:
        shards = [l.strip() for l in open(args.shards) if l.strip()]
    else:
        shards = list_shards(args.revision)
    random.Random(args.seed).shuffle(shards)
    est_per_file = 150e6
    n_train = int(args.target_tokens / est_per_file * 1.6) + 2  # generous: processing stops at the target anyway
    wanted = shards[: args.val_files + n_train]
    if args.max_files:
        wanted = wanted[: args.max_files]
    print(f"{len(shards)} shard files at revision {args.revision[:8]}; processing {len(wanted)} "
          f"({args.val_files} held out) with {args.procs} processes", flush=True)

    jobs = [(rel, str(out), args.revision, args.seed + i) for i, rel in enumerate(wanted)]
    entries: list[dict] = []
    with Pool(args.procs) as pool:
        for i, e in enumerate(pool.imap(tokenize_file, jobs), 1):
            entries.append(e)
            done_tokens = sum(x["tokens"] for x in entries[args.val_files:])
            print(f"[{i}/{len(jobs)}] {e['file']}: {e['tokens']/1e6:.1f}M tokens in {e['seconds']}s | train so far {done_tokens/1e9:.2f}B", flush=True)
            if done_tokens >= args.target_tokens:
                pool.terminate()
                break

    # workers killed by pool.terminate() leave partial files and cached downloads behind
    for leftover in (out / "shards").glob("*.bin.tmp"):
        leftover.unlink()
    import shutil
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    shutil.rmtree(Path(hf_home) / "hub" / f"datasets--{DATASET.replace('/', '--')}", ignore_errors=True)

    val_entries, train_entries = entries[: args.val_files], entries[args.val_files :]
    # validation: the first val_blocks blocks of the held-out files, in file order
    if val_entries:
        val = np.concatenate([np.memmap(e["bin"], dtype=DTYPE, mode="r") for e in val_entries])
        val = val[: args.val_blocks * args.sequence_length]
    else:
        val = np.zeros(0, dtype=DTYPE)
    np.asarray(val).tofile(out / "val.bin")
    total, used = concatenate(train_entries, int(args.target_tokens), out / "train.bin")
    manifest = {
        "dataset": DATASET, "revision": args.revision, "seed": args.seed, "sequence_length": args.sequence_length,
        "eos": EOS, "packing": "EOS after every document, no BOS, documents shuffled within each file",
        "train": {"tokens": total, "blocks": total // args.sequence_length, "files": used},
        "val": {"tokens": int(len(val)), "blocks": int(len(val) // args.sequence_length), "files": val_entries},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"train.bin: {total/1e9:.3f}B tokens from {len(used)} files; val.bin: {len(val)/1e6:.1f}M tokens from {len(val_entries)} held-out files", flush=True)


if __name__ == "__main__":
    main()
