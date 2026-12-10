from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .diffusion import subs_log_probs


@dataclass
class GenerationResult:
    tokens: Tensor
    forward_passes: int
    committed_per_step: list[list[int]]


def _draw_predictions(
    log_probs: Tensor,
    temperature: float,
    top_p: float,
    greedy: bool,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    if greedy:
        confidence, predictions = log_probs.exp().max(dim=-1)
        return predictions, confidence
    logits = log_probs / max(temperature, 1e-6)
    probabilities = logits.softmax(dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_ids = probabilities.sort(dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        remove = cumulative - sorted_probs >= top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_rank = torch.multinomial(
            sorted_probs.reshape(-1, sorted_probs.shape[-1]), 1, generator=generator
        ).reshape(probabilities.shape[:-1])
        predictions = sorted_ids.gather(-1, sampled_rank.unsqueeze(-1)).squeeze(-1)
    else:
        predictions = torch.multinomial(
            probabilities.reshape(-1, probabilities.shape[-1]), 1, generator=generator
        ).reshape(probabilities.shape[:-1])
    confidence = probabilities.gather(-1, predictions.unsqueeze(-1)).squeeze(-1)
    return predictions, confidence


def _commit_top_p_positions(
    tokens: Tensor,
    open_mask: Tensor,
    predictions: Tensor,
    confidence: Tensor,
    positions_per_step: int,
) -> list[int]:
    committed: list[int] = []
    for batch_index in range(tokens.shape[0]):
        open_positions = torch.where(open_mask[batch_index])[0]
        count = min(positions_per_step, int(open_positions.numel()))
        if count == 0:
            committed.append(0)
            continue
        scores = confidence[batch_index, open_positions]
        selected = open_positions[torch.topk(scores, count, sorted=False).indices]
        tokens[batch_index, selected] = predictions[batch_index, selected]
        committed.append(count)
    return committed


@torch.inference_mode()
def generate(
    model,
    input_ids: Tensor,
    mask_token_id: int,
    p: int = 8,
    attention_mask: Tensor | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    greedy: bool = True,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Fixed greedy schedule: commit p highest-confidence open positions each pass."""
    if p < 1:
        raise ValueError("p must be at least 1")
    tokens = input_ids.clone()
    if attention_mask is None:
        attention_mask = torch.ones_like(tokens, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    initial_open = tokens.eq(mask_token_id) & attention_mask
    maximum_steps = math.ceil(initial_open.sum(dim=1).max().item() / p)
    history: list[list[int]] = []
    passes = 0
    while True:
        open_mask = tokens.eq(mask_token_id) & attention_mask
        if not open_mask.any():
            break
        remaining = open_mask.sum(dim=1)
        remaining_steps = torch.ceil(remaining.float() / p).clamp_min(1)
        t = remaining_steps / max(maximum_steps, 1)
        logits = model(tokens, t, attention_mask)
        log_probs = subs_log_probs(logits, tokens, mask_token_id)
        predictions, confidence = _draw_predictions(
            log_probs, temperature, top_p, greedy, generator
        )
        history.append(
            _commit_top_p_positions(tokens, open_mask, predictions, confidence, p)
        )
        passes += 1
    return GenerationResult(tokens=tokens, forward_passes=passes, committed_per_step=history)


@torch.inference_mode()
def generate_blockwise(
    model,
    prompt_ids: Tensor,
    generation_length: int,
    mask_token_id: int,
    block_length: int = 32,
    p: int = 8,
    temperature: float = 1.0,
    top_p: float = 1.0,
    greedy: bool = True,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Semi-autoregressive block generation with forward-state/KV caching."""
    if generation_length < 1 or block_length < 1:
        raise ValueError("generation_length and block_length must be positive")
    batch = prompt_ids.shape[0]
    device = prompt_ids.device
    cache = None
    if use_cache:
        cache = model.init_cache(batch, device, next(model.parameters()).dtype)
        if prompt_ids.shape[1]:
            prompt_time = torch.zeros_like(prompt_ids, dtype=torch.float32)
            _, cache = model(prompt_ids, prompt_time, return_cache=True, cache=cache)
    completed = prompt_ids.clone()
    all_history: list[list[int]] = []
    passes = 0
    for start in range(0, generation_length, block_length):
        current_length = min(block_length, generation_length - start)
        current = torch.full(
            (batch, current_length), mask_token_id, dtype=torch.long, device=device
        )
        maximum_steps = math.ceil(current_length / p)
        while current.eq(mask_token_id).any():
            open_mask = current.eq(mask_token_id)
            remaining = open_mask.sum(dim=1)
            remaining_steps = torch.ceil(remaining.float() / p).clamp_min(1)
            t = remaining_steps / max(maximum_steps, 1)
            if use_cache:
                logits = model(current, t, cache=cache)
            else:
                full = torch.cat((completed, current), dim=1)
                full_t = torch.cat(
                    (
                        torch.zeros_like(completed, dtype=torch.float32),
                        t[:, None].expand(batch, current_length),
                    ),
                    dim=1,
                )
                logits = model(full, full_t)[:, -current_length:]
            log_probs = subs_log_probs(logits, current, mask_token_id)
            predictions, confidence = _draw_predictions(
                log_probs, temperature, top_p, greedy, generator
            )
            all_history.append(
                _commit_top_p_positions(current, open_mask, predictions, confidence, p)
            )
            passes += 1
        if use_cache:
            final_t = torch.zeros_like(current, dtype=torch.float32)
            _, cache = model(current, final_t, cache=cache, return_cache=True)
        completed = torch.cat((completed, current), dim=1)
    return GenerationResult(completed, passes, all_history)
