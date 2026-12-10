from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass
class DiffusionLoss:
    loss: Tensor
    nll_sum: Tensor
    token_count: Tensor
    masked_count: Tensor
    timesteps: Tensor
    noisy_tokens: Tensor
    content_nll_sum: Tensor | None = None     # SFT mode: the response up to and including its first EOS
    content_count: Tensor | None = None


def sample_antithetic_timesteps(
    batch_size: int,
    device: torch.device,
    epsilon: float = 1e-3,
    antithetic: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    random = torch.rand(batch_size, device=device, generator=generator)
    if antithetic and batch_size > 1:
        offsets = torch.arange(batch_size, device=device, dtype=random.dtype) / batch_size
        random = (random / batch_size + offsets) % 1.0
    return epsilon + (1.0 - epsilon) * random


def corrupt_tokens(
    input_ids: Tensor,
    timesteps: Tensor,
    mask_token_id: int,
    attention_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    if timesteps.ndim != 1 or timesteps.shape[0] != input_ids.shape[0]:
        raise ValueError("timesteps must have shape [batch]")
    probabilities = timesteps[:, None].expand_as(input_ids)
    corrupted = torch.rand(input_ids.shape, device=input_ids.device, generator=generator) < probabilities
    if attention_mask is not None:
        corrupted &= attention_mask.bool()
    noisy = torch.where(corrupted, mask_token_id, input_ids)
    return noisy, corrupted


def subs_log_probs(logits: Tensor, noisy_tokens: Tensor, mask_token_id: int) -> Tensor:
    """Apply SUBS: never predict MASK and copy every already-unmasked token."""
    logits = logits.float().clone()
    logits[..., mask_token_id] = -torch.inf
    log_probs = F.log_softmax(logits, dim=-1)
    observed = noisy_tokens.ne(mask_token_id)
    if observed.any():
        log_probs[observed] = -torch.inf
        log_probs[observed, noisy_tokens[observed]] = 0.0
    return log_probs


def masked_diffusion_loss(
    model,
    input_ids: Tensor,
    mask_token_id: int,
    attention_mask: Tensor | None = None,
    epsilon: float = 1e-3,
    antithetic: bool = True,
    timesteps: Tensor | None = None,
    generator: torch.Generator | None = None,
    response_start: int | Tensor = 0,
    eos_token_id: int | None = None,
) -> DiffusionLoss:
    """Continuous-time absorbing-state ELBO estimator from the paper's Eq. (4).

    `response_start > 0` is the SFT mode (one example per row: a prompt in [0, response_start), its response and
    EOS padding after it): only response-slot positions are corrupted and scored, the prompt is never masked, the loss
    is normalised by the number of response-slot positions, and the model's time input is the row's actual masked
    fraction n_masked / L -- what mamba2pd's sampler passes at decoding time -- while the corruption rate t still sets
    the ELBO weight 1/t. The model is called without an attention mask (DiffusionBlock zeroes masked-out hidden
    states, which must not happen to the prompt). `response_start` may be a per-row [B] tensor (rows with different
    prompt slots); with `eos_token_id` the result also carries the NELBO of the content alone (the response up to and
    including its first EOS), the number that tracks answer quality when most of the slot is EOS padding."""
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    if timesteps is None:
        timesteps = sample_antithetic_timesteps(
            input_ids.shape[0], input_ids.device, epsilon, antithetic, generator
        )
    sft = (bool((response_start > 0).any()) if torch.is_tensor(response_start) else response_start > 0)
    if sft:
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)
        rs = (response_start.to(input_ids.device).view(-1, 1) if torch.is_tensor(response_start)
              else torch.full((input_ids.shape[0], 1), int(response_start), device=input_ids.device))
        slot = (pos[None, :] >= rs) & attention_mask
        noisy, corrupted = corrupt_tokens(input_ids, timesteps, mask_token_id, slot, generator)
        time_input = corrupted.float().mean(dim=1)
        # the output layer only where the loss looks (corrupted response positions), inside the model's forward so
        # DDP sees every parameter used in its own forward
        if _accepts_gather(model):
            logits = model(noisy, time_input, gather_mask=corrupted)
        else:                      # a model without gather_mask (tests' stand-ins): full logits, then gather
            logits = model(noisy, time_input)[corrupted]
        logits = logits.float()
        logits[..., mask_token_id] = -torch.inf
        weights = ((1.0 - epsilon) / timesteps.clamp_min(epsilon))[:, None].expand_as(input_ids)[corrupted]
        weighted_sel = F.cross_entropy(logits, input_ids[corrupted], reduction="none") * weights
        valid_tokens = slot.sum().clamp_min(1)
        content_nll = content_count = None
        if eos_token_id is not None:
            is_eos = slot & input_ids.eq(eos_token_id)
            first = torch.where(is_eos.any(dim=1), is_eos.float().argmax(dim=1), torch.full_like(rs[:, 0], input_ids.shape[1] - 1))
            content = slot & (pos[None, :] <= first[:, None])
            content_nll = (weighted_sel * content[corrupted]).detach().sum()
            content_count = content.sum().detach()
        return DiffusionLoss(loss=weighted_sel.sum() / valid_tokens, nll_sum=weighted_sel.detach().sum(),
                             token_count=valid_tokens.detach(), masked_count=corrupted.sum().detach(),
                             timesteps=timesteps.detach(), noisy_tokens=noisy.detach(),
                             content_nll_sum=content_nll, content_count=content_count)
    noisy, corrupted = corrupt_tokens(
        input_ids, timesteps, mask_token_id, attention_mask, generator
    )
    logits = model(noisy, timesteps, attention_mask)
    logits = logits.float()
    logits[..., mask_token_id] = -torch.inf
    token_nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        input_ids.reshape(-1),
        reduction="none",
    ).reshape_as(input_ids)
    # With t ~ Uniform[e,1], this factor is the Monte-Carlo integral measure.
    weights = (1.0 - epsilon) / timesteps.clamp_min(epsilon)
    weighted = token_nll * corrupted * weights[:, None]
    valid_tokens = attention_mask.sum().clamp_min(1)
    return DiffusionLoss(
        loss=weighted.sum() / valid_tokens,
        nll_sum=weighted.detach().sum(),
        token_count=valid_tokens.detach(),
        masked_count=corrupted.sum().detach(),
        timesteps=timesteps.detach(),
        noisy_tokens=noisy.detach(),
    )


def _accepts_gather(model) -> bool:
    """Whether the (possibly DDP- or torch.compile-wrapped) model's forward takes `gather_mask`."""
    import inspect
    inner = getattr(model, "module", model)
    inner = getattr(inner, "_orig_mod", inner)
    try:
        return "gather_mask" in inspect.signature(inner.forward).parameters
    except (TypeError, ValueError):
        return False


@torch.no_grad()
def estimate_nelbo(
    model,
    batches,
    mask_token_id: int,
    mc_samples: int = 32,
    epsilon: float = 1e-3,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    nll_sum = 0.0
    token_count = 0.0
    device = next(model.parameters()).device
    for batch_index, batch in enumerate(batches):
        if max_batches is not None and batch_index >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)
        batch_nll = 0.0
        for _ in range(mc_samples):
            result = masked_diffusion_loss(
                model,
                input_ids,
                mask_token_id,
                attention_mask,
                epsilon=epsilon,
                antithetic=True,
            )
            batch_nll += float(result.nll_sum)
        nll_sum += batch_nll / mc_samples
        token_count += float(attention_mask.sum())
    mean_nll = nll_sum / max(token_count, 1.0)
    return {
        "nelbo_nats": mean_nll,
        "perplexity_upper_bound": float(torch.exp(torch.tensor(mean_nll))),
        "tokens": token_count,
        "mc_samples": float(mc_samples),
    }
