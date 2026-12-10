from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .config import DataConfig, ModelConfig


def distributed_rank() -> tuple[int, int]:
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def build_tokenizer(data_config: DataConfig):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(data_config.tokenizer, use_fast=True)
    if tokenizer.eos_token is None:
        raise ValueError("the tokenizer needs an EOS token for packed language modeling")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "<|mask|>"})
    return tokenizer


def validate_tokenizer(tokenizer, model_config: ModelConfig) -> None:
    if len(tokenizer) != model_config.vocab_size:
        raise ValueError(
            f"tokenizer has {len(tokenizer)} entries but model.vocab_size={model_config.vocab_size}"
        )
    if tokenizer.mask_token_id != model_config.mask_token_id:
        raise ValueError(
            f"tokenizer mask id {tokenizer.mask_token_id} != model.mask_token_id "
            f"{model_config.mask_token_id}"
        )


class SyntheticTokenDataset(IterableDataset):
    def __init__(self, examples: int, sequence_length: int, vocab_size: int, mask_token_id: int, seed: int):
        self.examples = examples
        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        rank, world = distributed_rank()
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        workers = 1 if worker is None else worker.num_workers
        shard_id = rank * workers + worker_id
        shards = world * workers
        generator = torch.Generator().manual_seed(self.seed + shard_id)
        allowed = self.vocab_size - 1
        for index in range(shard_id, self.examples, shards):
            del index
            ids = torch.randint(0, allowed, (self.sequence_length,), generator=generator)
            ids[ids >= self.mask_token_id] += 1
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _local_documents(path: str, text_field: str) -> Iterator[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        if Path(path).suffix.lower() == ".jsonl":
            for line in handle:
                if line.strip():
                    yield str(json.loads(line)[text_field])
        else:
            for line in handle:
                if line.strip():
                    yield line.rstrip("\n")


class PackedTextDataset(IterableDataset):
    def __init__(
        self,
        documents: Iterable[dict[str, Any]] | None,
        local_path: str | None,
        tokenizer,
        sequence_length: int,
        text_field: str,
        add_eos: bool,
    ):
        self.documents = documents
        self.local_path = local_path
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.text_field = text_field
        self.add_eos = add_eos

    def _iter_documents(self) -> Iterator[str]:
        if self.local_path:
            yield from _local_documents(self.local_path, self.text_field)
            return
        if self.documents is None:
            raise RuntimeError("no document source configured")
        for row in self.documents:
            yield str(row[self.text_field])

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        rank, world = distributed_rank()
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        workers = 1 if worker is None else worker.num_workers
        shard_id = rank * workers + worker_id
        shards = world * workers
        buffer: list[int] = []
        for document_index, text in enumerate(self._iter_documents()):
            if document_index % shards != shard_id:
                continue
            tokens = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            buffer.extend(tokens)
            if self.add_eos:
                buffer.append(self.tokenizer.eos_token_id)
            while len(buffer) >= self.sequence_length:
                block = torch.tensor(buffer[: self.sequence_length], dtype=torch.long)
                del buffer[: self.sequence_length]
                yield {"input_ids": block, "attention_mask": torch.ones_like(block)}


def build_dataset(config: DataConfig, model_config: ModelConfig, split: str, seed: int, tokenizer=None):
    if config.synthetic:
        return SyntheticTokenDataset(
            config.synthetic_examples,
            config.sequence_length,
            model_config.vocab_size,
            model_config.mask_token_id,
            seed + (0 if split == config.train_split else 10_000),
        )
    if tokenizer is None:
        raise ValueError("a tokenizer is required for text data")
    local_path = config.local_train if split == config.train_split else config.local_validation
    documents = None
    if local_path is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError("install the 'datasets' package to load Hugging Face data") from exc
        documents = load_dataset(
            config.dataset,
            config.dataset_config,
            split=split,
            streaming=config.streaming,
        )
    return PackedTextDataset(
        documents,
        local_path,
        tokenizer,
        config.sequence_length,
        config.text_field,
        config.add_eos,
    )


def build_dataloader(dataset, batch_size: int, num_workers: int = 0) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )



# ---------------------------------------------------------------------------------------------
# Pre-tokenized token stream (scripts/diffumamba/prep_dclm.py writes it): a flat uint16 array of
# GPT-2 ids with EOS after every document. Training reads fixed-length blocks by index, so the data
# order is a pure function of (seed, step) and a resumed job continues exactly where it stopped.
# ---------------------------------------------------------------------------------------------

import math as _math

import numpy as np


class TokenBlocks:
    """Fixed-length blocks from a uint16 memmap, visited in a seeded affine permutation.

    Block i of the file is tokens [i*L, (i+1)*L). Sample s of the run reads block (a*s + b) mod n with
    gcd(a, n) = 1, so every block is used exactly once per pass and consecutive samples are far apart
    in the file. Passes beyond the first (s >= n) wrap around; for the 25B-token run n exceeds the
    number of samples, so no block repeats.
    """

    def __init__(self, path: str, sequence_length: int, seed: int = 17, shuffle: bool = True, reshuffle_epochs: bool = False):
        self.path = str(path)
        self.sequence_length = sequence_length
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n_blocks = len(self.tokens) // sequence_length
        # SFT data (scripts/sft/prep_sft.py): `<name>.bnd` next to `<name>.bin` holds one uint16 per row, the first
        # position of that row's response slot; the batch then carries it as "response_start"
        side = self.path[: -len(".bin")] + ".bnd" if self.path.endswith(".bin") else None
        self.boundaries = np.fromfile(side, dtype=np.uint16) if side and os.path.exists(side) else None
        if self.boundaries is not None and len(self.boundaries) != self.n_blocks:
            raise ValueError(f"{side}: {len(self.boundaries)} boundaries for {self.n_blocks} rows")
        if self.n_blocks == 0:
            raise ValueError(f"{path} holds fewer than {sequence_length} tokens")
        self.shuffle = shuffle
        self.seed = seed
        self.reshuffle_epochs = bool(reshuffle_epochs)
        self.a, self.b = self._affine(0) if shuffle and self.n_blocks > 1 else (1, 0)
        self._epoch_ab = {0: (self.a, self.b)}

    def _affine(self, epoch: int) -> tuple[int, int]:
        rng = np.random.default_rng(self.seed if epoch == 0 else (self.seed, epoch))
        a = int(rng.integers(1, self.n_blocks)) | 1
        while _math.gcd(a, self.n_blocks) != 1:
            a = (a + 2) % self.n_blocks or 1
        return a, int(rng.integers(0, self.n_blocks))

    def __len__(self) -> int:
        return self.n_blocks

    def block_index(self, sample: int) -> int:
        """Pass e (samples [e*n, (e+1)*n)) visits every block once; with reshuffle_epochs each pass has its own
        permutation (still a pure function of the sample id, so resuming reproduces the order)."""
        if not (self.reshuffle_epochs and self.shuffle and self.n_blocks > 1):
            return (self.a * sample + self.b) % self.n_blocks
        epoch = sample // self.n_blocks
        if epoch not in self._epoch_ab:
            self._epoch_ab[epoch] = self._affine(epoch)
        a, b = self._epoch_ab[epoch]
        return (a * sample + b) % self.n_blocks

    def batch(self, samples: Iterable[int]) -> dict[str, torch.Tensor]:
        rows, bnd = [], []
        for s in samples:
            b = self.block_index(int(s))
            i = b * self.sequence_length
            rows.append(np.asarray(self.tokens[i : i + self.sequence_length], dtype=np.int64))
            if self.boundaries is not None:
                bnd.append(int(self.boundaries[b]))
        ids = torch.from_numpy(np.stack(rows))
        out = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if self.boundaries is not None:
            out["response_start"] = torch.tensor(bnd, dtype=torch.long)
        return out


def rank_samples(step: int, micro_step: int, rank: int, world: int, micro_batch: int, global_batch: int) -> range:
    """The global sample ids one rank consumes at one micro-step of one optimizer step.

    Samples are numbered consecutively; optimizer step k covers [k*G, (k+1)*G). Inside a step the
    accumulation micro-steps are laid out rank-major so that any (world, micro_batch) split of the same
    global batch sees the same set of samples.
    """
    base = step * global_batch + (micro_step * world + rank) * micro_batch
    return range(base, base + micro_batch)
