from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar


@dataclass
class ModelConfig:
    variant: str = "diffumamba"  # diffutran | diffumamba | diffumamba_h
    vocab_size: int = 50_258
    mask_token_id: int = 50_257
    pad_token_id: int = 50_256
    max_length: int = 1_024
    n_layers: int = 24
    d_model: int = 960
    n_heads: int = 24
    mlp_ratio_transformer: float = 4.0
    mlp_ratio_mamba: float = 2.0
    dropout: float = 0.0
    time_embed_dim: int = 128
    position_encoding: str = "rope"
    rope_base: float = 10_000.0
    mamba_impl: str = "mamba_ssm"  # official CUDA backend; reference is for CPU tests
    d_state: int = 128
    d_conv: int = 4
    expand: int = 2
    headdim: int = 32
    attention_every: int = 5
    tie_embeddings: bool = False

    def validate(self) -> None:
        if self.variant not in {"diffutran", "diffumamba", "diffumamba_h"}:
            raise ValueError(f"unknown model variant: {self.variant}")
        if self.mamba_impl not in {"mamba_ssm", "reference"}:
            raise ValueError("mamba_impl must be 'mamba_ssm' or 'reference'")
        if self.position_encoding not in {"rope", "none"}:
            raise ValueError("position_encoding must be 'rope' or 'none'")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.variant != "diffutran" and (self.d_model * self.expand) % self.headdim:
            raise ValueError("d_model * expand must be divisible by headdim")
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("mask_token_id must be inside the vocabulary")


@dataclass
class DataConfig:
    dataset: str = "mlfoundations/dclm-baseline-1.0"
    dataset_config: str | None = None
    train_split: str = "train"
    validation_split: str = "validation"
    text_field: str = "text"
    tokenizer: str = "gpt2"
    local_train: str | None = None
    local_validation: str | None = None
    streaming: bool = True
    synthetic: bool = False
    synthetic_examples: int = 4_096
    sequence_length: int = 1_024
    add_eos: bool = True
    num_workers: int = 0
    # Pre-tokenized uint16 token stream (scripts/diffumamba/prep_dclm.py). When local_train ends in
    # `.bin`, training reads fixed 1024-token blocks from it in a seeded permutation and never touches
    # the network; local_validation must then be a `.bin` as well (held-out files, never in train).
    block_seed: int = 17
    reshuffle_epochs: bool = False   # a different block permutation on every pass over the data (SFT runs several)


@dataclass
class TrainConfig:
    output_dir: str = "runs/diffumamba"
    seed: int = 17
    max_steps: int = 100_000
    micro_batch_size: int = 1
    global_batch_size: int = 512
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    warmup_steps: int = 2_000  # not reported; configurable reproduction default
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    ema_warmup: bool = True  # min(decay, (1+n)/(10+n)); MDLM's schedule, not stated in the paper
    sampling_epsilon: float = 1e-3
    antithetic_sampling: bool = True
    precision: str = "bf16"
    log_every: int = 10
    eval_every: int = 1_000
    save_every: int = 1_000
    keep_step_checkpoints: int = 2
    keep_steps: list[int] = field(default_factory=list)  # step checkpoints never pruned (e.g. the Chinchilla-budget step)
    validation_batches: int = 64  # per rank, streaming (HF dataset) mode only
    validation_blocks: int = 2048  # blocks mode: the first N held-out blocks, batches of 16, the same on any GPU shape
    validation_seed: int = 1234  # fixed t / mask draws so successive validations are comparable
    resume: str | None = None
    # SFT (docs/03 "Math and code SFT"): start from this checkpoint's EMA weights with a fresh optimizer / schedule / EMA,
    # and score only the response slot [sft_response_start, L) of one-example-per-row data (0 = pretraining)
    init_from: str | None = None
    sft_response_start: int = 0
    require_cuda: bool = True
    compile: bool = False
    wandb_enabled: bool = False
    wandb_project: str = "diffumamba"
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_run_name: str | None = None
    wandb_mode: str = "online"
    wandb_tags: list[str] = field(default_factory=list)


@dataclass
class EvalConfig:
    checkpoint: str | None = None
    batch_size: int = 1
    mc_samples: int = 32
    p: int = 8
    block_length: int = 32
    temperature: float = 1.0
    top_p: float = 1.0
    greedy: bool = True
    seed: int = 17


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def validate(self) -> None:
        self.model.validate()
        if self.data.sequence_length > self.model.max_length:
            raise ValueError("data.sequence_length exceeds model.max_length")
        if self.train.global_batch_size < self.train.micro_batch_size:
            raise ValueError("global_batch_size must be >= micro_batch_size")
        if not 0 < self.train.sampling_epsilon < 1:
            raise ValueError("sampling_epsilon must be in (0, 1)")
        if self.train.keep_step_checkpoints < 0:
            raise ValueError("keep_step_checkpoints must be non-negative")
        if not 0 <= self.train.sft_response_start < self.data.sequence_length:
            raise ValueError("train.sft_response_start must be in [0, data.sequence_length)")
        if self.train.sft_response_start > 0 and not str(self.data.local_train or "").endswith(".bin"):
            raise ValueError("SFT (train.sft_response_start > 0) needs one-example-per-row .bin data (scripts/sft/prep_sft.py)")
        if self.train.wandb_mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb_mode must be online, offline, or disabled")
        if self.train.wandb_enabled and not self.train.wandb_project:
            raise ValueError("wandb_project must be non-empty when W&B is enabled")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _update_dataclass(instance: T, values: dict[str, Any]) -> T:
    valid = {f.name: f for f in fields(instance)}
    unknown = set(values) - set(valid)
    if unknown:
        raise ValueError(f"unknown config keys for {type(instance).__name__}: {sorted(unknown)}")
    for name, value in values.items():
        current = getattr(instance, name)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(instance, name, value)
    return instance


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    config = _update_dataclass(ExperimentConfig(), raw)
    if overrides:
        for dotted_key, value in overrides.items():
            target: Any = config
            parts = dotted_key.split(".")
            for part in parts[:-1]:
                target = getattr(target, part)
            if not hasattr(target, parts[-1]):
                raise ValueError(f"unknown override: {dotted_key}")
            setattr(target, parts[-1], value)
    config.validate()
    return config


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    config = _update_dataclass(ExperimentConfig(), raw)
    config.validate()
    return config


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2)
        handle.write("\n")
