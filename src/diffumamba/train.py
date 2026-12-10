from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import signal
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ExperimentConfig, load_config, save_config
from .data import TokenBlocks, build_dataloader, build_dataset, build_tokenizer, rank_samples, validate_tokenizer
from .diffusion import masked_diffusion_loss
from .ema import ExponentialMovingAverage
from .model import DiffuMambaLM


def setup_distributed() -> tuple[int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        # rank 0 writes a 4.7 GB latest.pt (and may copy it once more) while the others wait in a barrier; the
        # default 10 min NCCL watchdog would abort them on a slow /scratch. torchrun still ends the job at once
        # if a rank dies, so the long timeout only covers slow file systems.
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    return rank, world, local_rank


def seed_everything(seed: int, rank: int) -> None:
    seed = (seed + rank) % 2**32   # numpy rejects seeds >= 2**32; the resume seed (seed + 100_003 * step) passes it at step 42,949
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(model: torch.nn.Module, config) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith("bias") or getattr(parameter, "_no_weight_decay", False):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.adam_eps,
    )


def make_scheduler(optimizer, config):
    minimum_ratio = config.min_learning_rate / config.learning_rate

    def schedule(step: int) -> float:
        if step < config.warmup_steps:
            return (step + 1) / max(config.warmup_steps, 1)
        progress = (step - config.warmup_steps) / max(config.max_steps - config.warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


@torch.no_grad()
def validate(model, loader, config, device, batches: int, generator=None) -> dict[str, float]:
    """Single-t-per-sequence ELBO on `batches` batches. `loader` is a DataLoader (streaming data) or a
    callable batch_index -> batch (TokenBlocks). A fixed `generator` makes the t and mask draws identical
    every time, so successive validations differ only through the weights."""
    model.eval()
    total_nll = torch.zeros((), device=device)
    total_tokens = torch.zeros((), device=device)
    content_nll = torch.zeros((), device=device)
    content_tokens = torch.zeros((), device=device)
    iterator = None if callable(loader) else iter(loader)
    for batch_index in range(batches):
        if iterator is None:
            batch = loader(batch_index)
            if batch is None:
                break
        else:
            try:
                batch = next(iterator)
            except StopIteration:
                break
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with _autocast_context(device, config.train.precision):
            result = masked_diffusion_loss(
                model,
                ids,
                config.model.mask_token_id,
                mask,
                config.train.sampling_epsilon,
                config.train.antithetic_sampling,
                generator=generator,
                response_start=_response_start(batch, config, device),
                eos_token_id=config.model.pad_token_id if config.train.sft_response_start > 0 else None,
            )
        total_nll += result.nll_sum
        total_tokens += result.token_count
        if result.content_nll_sum is not None:
            content_nll += result.content_nll_sum
            content_tokens += result.content_count
    if dist.is_initialized():
        for tensor in (total_nll, total_tokens, content_nll, content_tokens):
            dist.all_reduce(tensor)
    mean = total_nll / total_tokens.clamp_min(1)
    model.train()
    out = {"val_nelbo": float(mean), "val_ppl_upper": float(mean.exp())}
    if float(content_tokens) > 0:
        cm = content_nll / content_tokens
        out.update(val_nelbo_content=float(cm), val_ppl_content_upper=float(cm.exp()))
    return out


def _response_start(batch, config, device):
    """SFT: the batch's per-row response slot (TokenBlocks' .bnd sidecar) or the configured fixed one; 0 = pretraining."""
    if config.train.sft_response_start <= 0:
        return 0
    rs = batch.get("response_start")
    return rs.to(device) if rs is not None else config.train.sft_response_start


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _prune_step_checkpoints(output_dir: Path, keep: int, keep_steps=()) -> None:
    keep_names = {f"step-{int(step):08d}.pt" for step in keep_steps}
    checkpoints = [c for c in sorted(output_dir.glob("step-*.pt")) if c.name not in keep_names]
    stale = checkpoints if keep == 0 else checkpoints[:-keep]
    for checkpoint in stale:
        checkpoint.unlink()


def _link_or_copy(source: Path, destination: Path) -> None:
    """The step checkpoint is the same bytes as latest.pt: hard-link it instead of writing 4.7 GB twice."""
    import shutil

    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _init_wandb(config: ExperimentConfig, output_dir: Path, parameter_count: int):
    if not config.train.wandb_enabled:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "W&B logging is enabled but wandb is not installed. "
            "Install requirements-diffumamba.txt in the DiffuMamba environment."
        ) from exc

    # The stable ID lets an interrupted Slurm task resume the same W&B run when
    # it is resubmitted with the same output directory.
    stable_id = hashlib.sha1(str(output_dir.resolve()).encode("utf-8")).hexdigest()[:16]
    run_config = config.to_dict()
    run_config["runtime"] = {
        "parameter_count": parameter_count,
        "tokens_per_optimizer_step": (
            config.train.global_batch_size * config.data.sequence_length
        ),
        "target_tokens": (
            config.train.max_steps
            * config.train.global_batch_size
            * config.data.sequence_length
        ),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
    }
    try:
        run = wandb.init(
            project=config.train.wandb_project,
            entity=config.train.wandb_entity,
            group=config.train.wandb_group,
            name=config.train.wandb_run_name or output_dir.name,
            id=stable_id,
            resume="allow",
            mode=config.train.wandb_mode,
            tags=config.train.wandb_tags or None,
            config=run_config,
            dir=str(output_dir),
            job_type="train",
        )
    except Exception as exc:  # a dashboard outage or a bad key must not cost a 25-hour run
        print(f"W&B disabled for this run: {type(exc).__name__}: {exc}", flush=True)
        return None
    try:
        # the record's own "step" is the x-axis: with the stable run id, a link that resumes from an older latest.pt
        # re-logs steps below the run's last W&B step, which W&B silently drops when step= is passed to log()
        run.define_metric("step")
        run.define_metric("*", step_metric="step")
    except Exception as exc:
        print(f"W&B define_metric failed: {exc}", flush=True)
    return run


def train(config: ExperimentConfig) -> None:
    rank, world, local_rank = setup_distributed()
    seed_everything(config.train.seed, rank)
    if config.train.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this config, but torch.cuda.is_available() is false")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    output_dir = Path(config.train.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_config(config, output_dir / "resolved_config.json")

    micro = config.train.micro_batch_size
    blocks_mode = bool(config.data.local_train and str(config.data.local_train).endswith(".bin"))
    # pre-tokenized blocks carry their ids already; the tokenizer is only saved for later evaluation
    tokenizer = None if (config.data.synthetic or blocks_mode) else build_tokenizer(config.data)
    if tokenizer is not None:
        validate_tokenizer(tokenizer, config.model)
        if rank == 0:
            tokenizer.save_pretrained(output_dir / "tokenizer")
    elif blocks_mode and rank == 0 and config.model.vocab_size == 50_258:
        try:
            build_tokenizer(config.data).save_pretrained(output_dir / "tokenizer")
        except Exception as exc:  # offline node: not fatal, evaluation rebuilds it from data.tokenizer
            print(f"tokenizer not saved: {exc}", flush=True)
    if blocks_mode:
        if not (config.data.local_validation and str(config.data.local_validation).endswith(".bin")):
            raise ValueError("with a .bin local_train, local_validation must be a held-out .bin as well")
        train_blocks = TokenBlocks(config.data.local_train, config.data.sequence_length, config.data.block_seed,
                                   reshuffle_epochs=config.data.reshuffle_epochs)
        if config.train.sft_response_start > 0:
            if train_blocks.boundaries is None:
                raise ValueError(f"SFT data {config.data.local_train} has no .bnd sidecar (rebuild with scripts/sft/prep_sft.py)")
            lo = int(train_blocks.boundaries.min())
            if lo != config.train.sft_response_start:
                raise ValueError(f"train.sft_response_start {config.train.sft_response_start} != the data's smallest slot {lo}")
        val_blocks = TokenBlocks(config.data.local_validation, config.data.sequence_length, shuffle=False)
        needed = config.train.max_steps * config.train.global_batch_size
        if rank == 0:
            passes = needed / len(train_blocks)
            print(json.dumps({"train_blocks": len(train_blocks), "train_tokens": len(train_blocks) * config.data.sequence_length,
                              "samples_needed": needed, "passes_over_data": round(passes, 3),
                              "val_blocks": len(val_blocks)}), flush=True)
            if passes > 1.0:
                print(f"WARNING: {passes:.2f} passes over the training tokens; blocks will repeat", flush=True)

        # the same validation set whatever the GPU shape: the first validation_blocks held-out blocks in batches
        # of 16, batch b = blocks 16b..16b+15, rank r scoring b = r, r + world, ...; the t/mask draws of batch b
        # come from the generator reseeded with validation_seed + b, so a takeover between 2 x 16 and 4 x 32
        # changes neither the blocks nor the draws and val_nelbo stays comparable across links
        val_micro = 16
        val_total_batches = math.ceil(min(config.train.validation_blocks, len(val_blocks)) / val_micro)
        val_batches_per_rank = math.ceil(val_total_batches / world)

        def validation_loader(batch_index: int):
            b = batch_index * world + rank
            if b >= val_total_batches:
                return None
            start = b * val_micro
            stop = min(start + val_micro, len(val_blocks), config.train.validation_blocks)
            val_generator.manual_seed(config.train.validation_seed + b)
            return val_blocks.batch(range(start, stop))

        train_loader = None
    else:
        train_data = build_dataset(
            config.data, config.model, config.data.train_split, config.train.seed, tokenizer
        )
        validation_data = build_dataset(
            config.data, config.model, config.data.validation_split, config.train.seed, tokenizer
        )
        train_loader = build_dataloader(train_data, micro, config.data.num_workers)
        validation_loader = build_dataloader(validation_data, micro, config.data.num_workers)
        val_batches_per_rank = config.train.validation_batches

    raw_model = DiffuMambaLM(config.model).to(device)
    if config.train.init_from and not config.train.resume:
        # SFT: the pretrained run's EMA weights (what evaluation uses), with a fresh optimizer, schedule and EMA below
        init = torch.load(config.train.init_from, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(init["model"])
        if init.get("ema") and init["ema"].get("shadow"):
            with torch.no_grad():
                params = dict(raw_model.named_parameters())
                shadow = init["ema"]["shadow"]
                missing = sorted(set(params) - set(shadow))
                if missing:
                    raise ValueError(f"init_from EMA lacks {len(missing)} parameters, e.g. {missing[:3]}")
                for name, value in shadow.items():
                    if name in params:
                        params[name].copy_(value.to(device=device, dtype=params[name].dtype))
        if rank == 0:
            print(json.dumps({"init_from": config.train.init_from, "init_step": int(init.get("step", -1)),
                              "init_weights": "ema" if init.get("ema") else "raw"}), flush=True)
        del init
    wandb_run = (
        _init_wandb(config, output_dir, raw_model.parameter_count()) if rank == 0 else None
    )
    optimizer = make_optimizer(raw_model, config.train)
    scheduler = make_scheduler(optimizer, config.train)
    ema = ExponentialMovingAverage(raw_model, config.train.ema_decay, warmup=config.train.ema_warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=config.train.precision == "fp16")
    step = 0
    if config.train.resume:
        try:
            state = load_checkpoint(
                config.train.resume, raw_model, optimizer, scheduler, ema, scaler, restore_rng=(rank == 0)
            )
        except Exception as exc:  # a latest.pt truncated by a node crash: fall back to the newest step checkpoint
            candidates = sorted(Path(config.train.resume).parent.glob("step-*.pt"))
            if not candidates:
                raise
            fallback = candidates[-1]
            print(f"WARNING: cannot load {config.train.resume} ({exc}); resuming from {fallback}", flush=True)
            state = load_checkpoint(fallback, raw_model, optimizer, scheduler, ema, scaler, restore_rng=(rank == 0))
        step = int(state["step"])
        if rank > 0:
            # latest.pt holds rank 0's generators; other ranks continue from a fresh (seed, rank, step) stream
            seed_everything(config.train.seed + 100_003 * step, rank)
    execution_model = (
        torch.compile(raw_model, mode="reduce-overhead", fullgraph=False)
        if config.train.compile
        else raw_model
    )
    model = (
        DistributedDataParallel(execution_model, device_ids=[local_rank], broadcast_buffers=False)
        if world > 1
        else execution_model
    )
    accumulation = config.train.global_batch_size // (config.train.micro_batch_size * world)
    if accumulation * config.train.micro_batch_size * world != config.train.global_batch_size:
        raise ValueError("global_batch_size must be divisible by micro_batch_size * world_size")

    log_path = output_dir / "train.jsonl"
    iterator = None if blocks_mode else iter(train_loader)
    stop_requested = {"flag": False}
    stop_file = output_dir / "STOP_NOW"  # the launcher touches this near the time limit; no signal has to reach us

    def _request_stop(signum, frame):  # noqa: ARG001
        stop_requested["flag"] = True
        print(f"signal {signum}: finishing the current step, saving latest.pt, exiting", flush=True)

    for _sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(_sig, _request_stop)
    window_steps = 0
    nonfinite_steps = 0
    val_generator = None
    if device.type == "cuda":
        val_generator = torch.Generator(device=device)
    else:
        val_generator = torch.Generator()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    window_loss = 0.0
    window_tokens = 0
    window_start = time.perf_counter()
    if step == 0 and config.train.init_from:
        # the starting point on the SFT validation set (the pretrained weights before any update)
        val_generator.manual_seed(config.train.validation_seed + rank)
        with ema.average_parameters(raw_model):
            metrics0 = validate(model, validation_loader, config, device, val_batches_per_rank, generator=val_generator)
        if rank == 0:
            metrics0["step"] = 0
            with (output_dir / "validation.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics0) + "\n")
            print(json.dumps(metrics0), flush=True)
    while step < config.train.max_steps:
        for micro_step in range(accumulation):
            if blocks_mode:
                batch = train_blocks.batch(
                    rank_samples(step, micro_step, rank, world, micro, config.train.global_batch_size)
                )
            else:
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    batch = next(iterator)
            ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            sync_context = (
                model.no_sync()
                if isinstance(model, DistributedDataParallel) and micro_step < accumulation - 1
                else nullcontext()
            )
            with sync_context, _autocast_context(device, config.train.precision):
                result = masked_diffusion_loss(
                    model,
                    ids,
                    config.model.mask_token_id,
                    attention_mask,
                    config.train.sampling_epsilon,
                    config.train.antithetic_sampling,
                    response_start=_response_start(batch, config, device),
                )
                loss = result.loss / accumulation
            scaler.scale(loss).backward()
            window_loss += float(result.loss.detach())
            window_tokens += int(attention_mask.sum())
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), config.train.grad_clip)
        if not scaler.is_enabled() and not torch.isfinite(grad_norm):
            # a non-finite gradient (bf16 overflow, an unlucky t near epsilon) would be applied as-is and lerped into
            # the EMA, and the chain would keep saving over its rollback points. Skip the update, keep the schedule
            # and the data order (the step still advances), give up after 20 in a row. grad_norm is identical on
            # every rank after DDP's all-reduce, so all ranks skip together.
            optimizer.zero_grad(set_to_none=True)
            nonfinite_steps += 1
            if rank == 0:
                print(json.dumps({"step": step + 1, "skipped_nonfinite_update": nonfinite_steps,
                                  "grad_norm": float(grad_norm)}), flush=True)
            if nonfinite_steps >= 20:
                raise RuntimeError("20 consecutive non-finite gradient steps: the run has diverged")
            scheduler.step()
            step += 1
            window_loss, window_tokens, window_start, window_steps = 0.0, 0, time.perf_counter(), 0
            continue
        nonfinite_steps = 0
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        ema.update(raw_model)
        step += 1
        window_steps += 1

        if rank == 0 and step % config.train.log_every == 0:
            elapsed = time.perf_counter() - window_start
            record = {
                "step": step,
                "loss": window_loss / (window_steps * accumulation),
                "learning_rate": scheduler.get_last_lr()[0],
                "grad_norm": float(grad_norm),
                "tokens_per_second": window_tokens * world / max(elapsed, 1e-9),
                "tokens_per_second_per_gpu": window_tokens / max(elapsed, 1e-9),
                "seconds_per_step": elapsed / window_steps,
                "ema_decay": ema.effective_decay(),
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0.0,
                "tokens_seen": step * config.train.global_batch_size * config.data.sequence_length,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if wandb_run is not None:
                wandb_run.log(record)   # x-axis is the record's own "step" (define_metric): re-logged steps after a crash-resume are not dropped
            window_loss, window_tokens, window_start, window_steps = 0.0, 0, time.perf_counter(), 0

        if step % config.train.eval_every == 0:
            val_generator.manual_seed(config.train.validation_seed + rank)
            with ema.average_parameters(raw_model):
                metrics = validate(
                    model,
                    validation_loader,
                    config,
                    device,
                    val_batches_per_rank,
                    generator=val_generator,
                )
            if rank == 0:
                metrics["step"] = step
                with (output_dir / "validation.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metrics) + "\n")
                print(json.dumps(metrics), flush=True)
                if wandb_run is not None:
                    wandb_run.log(metrics)

        if rank == 0 and stop_file.exists():
            stop_requested["flag"] = True
        if dist.is_initialized():
            # every rank must agree on stopping (signals can land a step apart), or the barrier deadlocks
            flag = torch.tensor([float(stop_requested["flag"])], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stop_requested["flag"] = bool(flag.item() > 0)
        if step % config.train.save_every == 0 or stop_requested["flag"]:
            if rank == 0:
                save_checkpoint(
                    output_dir / "latest.pt",
                    raw_model,
                    optimizer,
                    scheduler,
                    ema,
                    step,
                    config.to_dict(),
                    scaler,
                )
                if step % config.train.save_every == 0 or step in config.train.keep_steps:
                    _link_or_copy(output_dir / "latest.pt", output_dir / f"step-{step:08d}.pt")
                _prune_step_checkpoints(output_dir, config.train.keep_step_checkpoints, config.train.keep_steps)
            if dist.is_initialized():
                dist.barrier()
            if stop_requested["flag"]:
                if rank == 0 and stop_file.exists():
                    stop_file.unlink()
                print(json.dumps({"stopped_at_step": step, "resume": str(output_dir / "latest.pt")}), flush=True)
                if dist.is_initialized():
                    dist.destroy_process_group()
                return
    if rank == 0:
        save_checkpoint(
            output_dir / "final.pt",
            raw_model,
            optimizer,
            scheduler,
            ema,
            step,
            config.to_dict(),
            scaler,
        )
        if wandb_run is not None:
            wandb_run.summary["completed_steps"] = step
            wandb_run.summary["tokens_seen"] = (
                step * config.train.global_batch_size * config.data.sequence_length
            )
            wandb_run.finish()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DiffuTran, DiffuMamba, or DiffuMamba-H")
    parser.add_argument("--config", required=True, help="JSON experiment config")
    parser.add_argument("--resume", help="checkpoint to resume")
    parser.add_argument("--output-dir", help="override training output directory")
    parser.add_argument("--max-steps", type=int, help="override number of optimizer steps")
    parser.add_argument("--micro-batch-size", type=int, help="override per-GPU micro-batch (global batch stays)")
    parser.add_argument("--allow-cpu", action="store_true", help="allow reference CPU smoke training")
    parser.add_argument("--wandb", action="store_true", help="enable Weights & Biases logging")
    parser.add_argument("--wandb-project", help="Weights & Biases project")
    parser.add_argument("--wandb-entity", help="Weights & Biases entity/team")
    parser.add_argument("--wandb-group", help="group related W&B runs")
    parser.add_argument("--wandb-run-name", help="display name for this W&B run")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), help="W&B sync mode"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.resume:
        overrides["train.resume"] = args.resume
    if args.output_dir:
        overrides["train.output_dir"] = args.output_dir
    if args.max_steps is not None:
        overrides["train.max_steps"] = args.max_steps
    if args.micro_batch_size is not None:
        overrides["train.micro_batch_size"] = args.micro_batch_size
    if args.allow_cpu:
        overrides["train.require_cuda"] = False
        overrides["model.mamba_impl"] = "reference"
    if args.wandb:
        overrides["train.wandb_enabled"] = True
    for argument, key in (
        (args.wandb_project, "train.wandb_project"),
        (args.wandb_entity, "train.wandb_entity"),
        (args.wandb_group, "train.wandb_group"),
        (args.wandb_run_name, "train.wandb_run_name"),
        (args.wandb_mode, "train.wandb_mode"),
    ):
        if argument is not None:
            overrides[key] = argument
    train(load_config(args.config, overrides))


if __name__ == "__main__":
    main()
