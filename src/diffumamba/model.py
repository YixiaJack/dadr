from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        scale = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * scale.to(x.dtype)) * self.weight.to(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, frequency_dim: int = 128):
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = nn.Sequential(nn.Linear(frequency_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: Tensor) -> Tensor:
        half = self.frequency_dim // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = t.float().unsqueeze(-1) * frequencies
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if self.frequency_dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.out_proj(F.gelu(self.in_proj(x), approximate="tanh")))


class BidirectionalAttention(nn.Module):
    """Full attention with an append-only K/V cache for completed blocks."""

    def __init__(self, dim: int, heads: int, dropout: float, position_encoding: str, rope_base: float):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.position_encoding = position_encoding
        self.rope_base = rope_base

    def _shape(self, x: Tensor) -> Tensor:
        bsz, length, _ = x.shape
        return x.view(bsz, length, self.heads, self.head_dim).transpose(1, 2)

    def _rope(self, x: Tensor, offset: int) -> Tensor:
        if self.position_encoding == "none":
            return x
        rotary_dim = self.head_dim - self.head_dim % 2
        positions = torch.arange(offset, offset + x.shape[2], device=x.device, dtype=torch.float32)
        frequencies = self.rope_base ** (
            -torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim
        )
        angles = positions[:, None] * frequencies[None, :]
        cos = angles.cos().to(x.dtype)[None, None, :, :]
        sin = angles.sin().to(x.dtype)[None, None, :, :]
        rotary, remainder = x[..., :rotary_dim], x[..., rotary_dim:]
        even, odd = rotary[..., 0::2], rotary[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return torch.cat((rotated.flatten(-2), remainder), dim=-1)

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        cache: tuple[Tensor, Tensor] | None = None,
        return_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        query, key, value = self.qkv(x).chunk(3, dim=-1)
        query, key, value = self._shape(query), self._shape(key), self._shape(value)
        prefix_length = 0 if cache is None else cache[0].shape[2]
        query = self._rope(query, prefix_length)
        key = self._rope(key, prefix_length)
        current_key, current_value = key, value
        if cache is not None:
            key = torch.cat((cache[0], key), dim=2)
            value = torch.cat((cache[1], value), dim=2)
        attn_mask = None
        if attention_mask is not None:
            prefix = key.shape[2] - attention_mask.shape[1]
            full_mask = F.pad(attention_mask.bool(), (prefix, 0), value=True)
            attn_mask = full_mask[:, None, None, :]
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        output = output.transpose(1, 2).contiguous().view(x.shape)
        output = self.out(output)
        if not return_cache:
            return output
        new_cache = (
            torch.cat((cache[0], current_key), dim=2) if cache is not None else current_key,
            torch.cat((cache[1], current_value), dim=2) if cache is not None else current_value,
        )
        return output, new_cache


class ReferenceSelectiveSSM(nn.Module):
    """Readable selective SSM with state caching; intended for CPU tests, not scale runs."""

    def __init__(self, dim: int, d_state: int, expand: int, d_conv: int):
        super().__init__()
        self.dim = dim
        self.inner = dim * expand
        self.d_state = d_state
        self.in_proj = nn.Linear(dim, self.inner * 2, bias=False)
        self.conv = nn.Conv1d(
            self.inner, self.inner, d_conv, padding=d_conv - 1, groups=self.inner, bias=True
        )
        self.param_proj = nn.Linear(self.inner, 2 * d_state + self.inner, bias=False)
        self.a_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.d_skip = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, dim, bias=False)

    def empty_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        conv_state = torch.zeros(
            batch_size, self.inner, self.conv.kernel_size[0] - 1, device=device, dtype=dtype
        )
        ssm_state = torch.zeros(
            batch_size, self.inner, self.d_state, device=device, dtype=dtype
        )
        return conv_state, ssm_state

    def forward(
        self,
        x: Tensor,
        state: Tensor | None = None,
        return_state: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        value, gate = self.in_proj(x).chunk(2, dim=-1)
        if state is None:
            state = self.empty_state(x.shape[0], x.device, value.dtype)
        conv_state, ssm_state = state
        conv_outputs: list[Tensor] = []
        kernel = self.conv.weight[:, 0, :].to(value.dtype)
        for index in range(x.shape[1]):
            window = torch.cat((conv_state, value[:, index].unsqueeze(-1)), dim=-1)
            convolved = (window * kernel.unsqueeze(0)).sum(-1)
            if self.conv.bias is not None:
                convolved = convolved + self.conv.bias
            conv_outputs.append(F.silu(convolved))
            conv_state = window[:, :, 1:]
        value = torch.stack(conv_outputs, dim=1)
        b_raw, c_raw, dt_raw = self.param_proj(value).split(
            (self.d_state, self.d_state, self.inner), dim=-1
        )
        a = -self.a_log.float().exp().to(value.dtype)
        outputs: list[Tensor] = []
        for index in range(x.shape[1]):
            dt = F.softplus(dt_raw[:, index]).unsqueeze(-1)
            decay = torch.exp(dt * a.view(1, 1, -1))
            b_t = b_raw[:, index].unsqueeze(1)
            ssm_state = decay * ssm_state + dt * b_t * value[:, index].unsqueeze(-1)
            y = (ssm_state * c_raw[:, index].unsqueeze(1)).sum(-1)
            y = y + self.d_skip * value[:, index]
            outputs.append(y * F.silu(gate[:, index]))
        output = self.out_proj(torch.stack(outputs, dim=1))
        return (output, (conv_state, ssm_state)) if return_state else output


def _stride_safe_causal_conv1d(fn):
    """Wrap causal_conv1d_fn so a channel-last x whose batch or length stride is not a multiple of 8 (a view of a
    wider tensor, e.g. torch.split of Mamba2's in_proj output) is copied to a (B, L, D)-contiguous layout first,
    which has strides (L*D, 1, D) and passes the kernel's check whenever D itself is a multiple of 8."""
    def wrapped(x, *args, **kwargs):
        if x.dim() == 3 and x.stride(1) == 1 and (x.stride(0) % 8 or x.stride(2) % 8):
            x = x.transpose(1, 2).contiguous().transpose(1, 2)
        return fn(x, *args, **kwargs)
    wrapped._mamba2pd_stride_safe = True
    return wrapped


def _install_stride_safe_causal_conv1d() -> None:
    from mamba_ssm.modules import mamba2 as mamba2_module

    fn = getattr(mamba2_module, "causal_conv1d_fn", None)
    if fn is not None and not getattr(fn, "_mamba2pd_stride_safe", False):
        mamba2_module.causal_conv1d_fn = _stride_safe_causal_conv1d(fn)


class OfficialMamba2(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        try:
            from mamba_ssm import Mamba2
        except ImportError as exc:  # pragma: no cover - CUDA-only dependency
            raise ImportError(
                "mamba_ssm is required for paper-scale DiffuMamba. Install "
                "requirements-diffumamba-cuda.txt on a supported CUDA/Linux host, "
                "or set model.mamba_impl='reference' for CPU smoke tests."
            ) from exc
        self.layer_idx = layer_idx
        self.mixer = Mamba2(
            d_model=config.d_model,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
            headdim=config.headdim,
            layer_idx=layer_idx,
        )
        # Mamba2 packs z, xBC and dt into one in_proj of 2*d_inner + 2*ngroups*d_state + nheads columns; with the
        # paper's 960 / headdim 32 that is 4156, not a multiple of 8, and causal_conv1d rejects the channel-last
        # view of xBC that both the fused kernel and the split path hand it ("strides ... multiples of 8", the
        # first forward of the 290M run on Torch). The fused path cannot be fixed from outside, so such configs
        # use the split path, whose conv input goes through `_stride_safe_causal_conv1d` (one contiguous copy of
        # xBC per scan; nothing else changes). Configs whose width is a multiple of 8 keep the fused path.
        _install_stride_safe_causal_conv1d()
        self.mixer.use_mem_eff_path = self.mixer.in_proj.out_features % 8 == 0

    def empty_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Any:
        del device
        return self.mixer.allocate_inference_cache(batch_size, 1, dtype=dtype)

    def forward(self, x: Tensor, state: Any = None, return_state: bool = False):
        if state is None:
            output = self.mixer(x)
            return (output, None) if return_state else output
        conv_state, ssm_state = state
        local_state = (conv_state.clone(), ssm_state.clone())
        outputs = []
        # Mamba2.forward only consumes an existing convolution state through its
        # single-token step path. Iterating here preserves exact cache semantics;
        # a custom fused initial-state scan can replace this for maximum throughput.
        for index in range(x.shape[1]):
            output, _, _ = self.mixer.step(
                x[:, index : index + 1], local_state[0], local_state[1]
            )
            outputs.append(output)
        output = torch.cat(outputs, dim=1)
        return (output, local_state) if return_state else output


class BidirectionalMamba2(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        factory = OfficialMamba2 if config.mamba_impl == "mamba_ssm" else None
        if factory is None:
            self.forward_scan = ReferenceSelectiveSSM(
                config.d_model, config.d_state, config.expand, config.d_conv
            )
            self.reverse_scan = ReferenceSelectiveSSM(
                config.d_model, config.d_state, config.expand, config.d_conv
            )
        else:
            self.forward_scan = factory(config, 2 * layer_idx)
            self.reverse_scan = factory(config, 2 * layer_idx + 1)
        # the reverse branch's output in forward coordinates, through one module call whatever the segmentation
        # (mamba2pd.hooks reads it here: under Block-AR the reverse scan runs once per segment)
        self.reverse_tap = nn.Identity()

    def empty_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Any:
        return self.forward_scan.empty_state(batch_size, device, dtype)

    def forward(
        self,
        x: Tensor,
        cache: Any = None,
        return_cache: bool = False,
        reverse_segments: tuple[int, int] | None = None,
    ) -> Tensor | tuple[Tensor, Any]:
        forward_out = self.forward_scan(x, state=cache, return_state=return_cache)
        if return_cache:
            forward_out, next_cache = forward_out
        if reverse_segments is None:
            reverse_out = torch.flip(self.reverse_scan(torch.flip(x, dims=(1,))), dims=(1,))
        else:
            reverse_out = self._segmented_reverse(x, *reverse_segments)
        reverse_out = self.reverse_tap(reverse_out)
        output = forward_out + reverse_out
        return (output, next_cache) if return_cache else output

    def _segmented_reverse(self, x: Tensor, prefix: int, block: int) -> Tensor:
        """The reverse scan restricted to segments: [0, prefix) and then consecutive blocks of `block` positions
        (the last one may be shorter). This is the reverse branch of the paper's Block-AR inference (each block's
        reverse scan sees only that block; the prompt is one segment, as in sampling.generate_blockwise), computed
        for the whole sequence at once: the full blocks are folded into the batch so one scan call covers them."""
        batch, length, dim = x.shape
        if block < 1 or not 0 <= prefix <= length:
            raise ValueError(f"bad reverse segments prefix={prefix} block={block} for length {length}")

        def rev(seg: Tensor) -> Tensor:
            return torch.flip(self.reverse_scan(torch.flip(seg, dims=(1,))), dims=(1,))

        parts: list[Tensor] = []
        if prefix > 0:
            parts.append(rev(x[:, :prefix]))
        rest = length - prefix
        n_full = rest // block
        if n_full:
            body = x[:, prefix : prefix + n_full * block].reshape(batch * n_full, block, dim)
            parts.append(rev(body).reshape(batch, n_full * block, dim))
        if rest - n_full * block:
            parts.append(rev(x[:, prefix + n_full * block :]))
        return torch.cat(parts, dim=1)


@dataclass
class LayerCache:
    mixer: Any = None


@dataclass
class ModelCache:
    layers: list[LayerCache]
    length: int = 0


class DiffusionBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, kind: str):
        super().__init__()
        self.kind = kind
        self.norm1 = nn.LayerNorm(config.d_model, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.d_model, elementwise_affine=False, eps=1e-6)
        if kind == "attention":
            self.mixer = BidirectionalAttention(
                config.d_model,
                config.n_heads,
                config.dropout,
                config.position_encoding,
                config.rope_base,
            )
            ratio = (
                config.mlp_ratio_transformer
                if config.variant == "diffutran"
                else config.mlp_ratio_mamba
            )
        else:
            self.mixer = BidirectionalMamba2(config, layer_idx)
            ratio = config.mlp_ratio_mamba
        self.mlp = FeedForward(config.d_model, int(config.d_model * ratio), config.dropout)
        self.modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(config.time_embed_dim, 6 * config.d_model)
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    @staticmethod
    def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        return x * (1 + scale) + shift

    def forward(
        self,
        x: Tensor,
        time_embedding: Tensor,
        attention_mask: Tensor | None = None,
        cache: LayerCache | None = None,
        return_cache: bool = False,
        reverse_segments: tuple[int, int] | None = None,
    ) -> Tensor | tuple[Tensor, LayerCache]:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(time_embedding).chunk(6, -1)
        mixed_input = self._modulate(self.norm1(x), shift1, scale1)
        mixer_cache = None if cache is None else cache.mixer
        if self.kind == "attention":
            if reverse_segments is not None:
                raise NotImplementedError("block-restricted inference is implemented for Mamba blocks only")
            mixed = self.mixer(mixed_input, attention_mask, mixer_cache, return_cache)
        elif reverse_segments is not None:
            mixed = self.mixer(mixed_input, mixer_cache, return_cache, reverse_segments=reverse_segments)
        else:
            mixed = self.mixer(mixed_input, mixer_cache, return_cache)
        if return_cache:
            mixed, next_mixer_cache = mixed
        x = x + gate1 * mixed
        x = x + gate2 * self.mlp(self._modulate(self.norm2(x), shift2, scale2))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return (x, LayerCache(next_mixer_cache)) if return_cache else x


class FinalLayer(nn.Module):
    def __init__(self, dim: int, vocab_size: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.linear = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(self.norm(x))


class DiffuMambaLM(nn.Module):
    """DiffuTran, DiffuMamba, or DiffuMamba-H under one masked-diffusion API."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.time_embedding = TimestepEmbedder(config.time_embed_dim, config.time_embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        blocks = []
        for index in range(config.n_layers):
            if config.variant == "diffutran":
                kind = "attention"
            elif config.variant == "diffumamba_h" and index % config.attention_every == 0:
                kind = "attention"
            else:
                kind = "mamba"
            blocks.append(DiffusionBlock(config, index, kind))
        self.blocks = nn.ModuleList(blocks)
        self.final = FinalLayer(config.d_model, config.vocab_size)
        if config.tie_embeddings:
            self.final.linear.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def _normalize_time(self, t: Tensor, batch: int, length: int) -> Tensor:
        if t.ndim == 0:
            t = t.expand(batch, length)
        elif t.ndim == 1:
            t = t[:, None].expand(batch, length)
        elif t.shape != (batch, length):
            raise ValueError(f"t must be scalar, [B], or [B,L], got {tuple(t.shape)}")
        return t

    def forward(
        self,
        input_ids: Tensor,
        t: Tensor,
        attention_mask: Tensor | None = None,
        cache: ModelCache | None = None,
        return_cache: bool = False,
        reverse_segments: tuple[int, int] | None = None,
        gather_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, ModelCache]:
        """`gather_mask` [B, L] bool: apply the output layer only at those positions and return [N, V] logits (the SFT
        loss scores only corrupted response positions; the head over every position is ~15-20% of a step).

        `reverse_segments=(prefix, block)` restricts every reverse scan to the segments [0, prefix), then blocks of
        `block` positions. With per-position t that is clean (0) on the committed blocks, the outputs at the first
        incomplete block equal the cached Block-AR computation of `sampling.generate_blockwise` (forward state
        carried across blocks, reverse scan inside the current block): the forward scan is causal, the reverse scan
        is block-diagonal and everything else is position-wise, so later blocks cannot reach it."""
        batch, length = input_ids.shape
        t = self._normalize_time(t, batch, length)
        time_embedding = self.time_embedding(t)
        x = self.dropout(self.token_embedding(input_ids))
        next_layers: list[LayerCache] = []
        for index, block in enumerate(self.blocks):
            layer_cache = None if cache is None else cache.layers[index]
            if reverse_segments is not None:
                x = block(x, time_embedding, attention_mask, layer_cache, return_cache, reverse_segments=reverse_segments)
            else:
                x = block(x, time_embedding, attention_mask, layer_cache, return_cache)
            if return_cache:
                x, next_cache = x
                next_layers.append(next_cache)
        if gather_mask is not None:
            if return_cache:
                raise ValueError("gather_mask is a training option; it does not combine with return_cache")
            return self.final(x[gather_mask])
        logits = self.final(x)
        if not return_cache:
            return logits
        previous_length = 0 if cache is None else cache.length
        return logits, ModelCache(next_layers, previous_length + length)

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> ModelCache:
        layers: list[LayerCache] = []
        for block in self.blocks:
            if block.kind == "mamba":
                state = block.mixer.empty_cache(batch_size, device, dtype)
            else:
                state = None
            layers.append(LayerCache(state))
        return ModelCache(layers)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
