"""The official MDLM OpenWebText checkpoint (Sahoo et al. 2024, `kuleshov-group/mdlm-no_flashattn-fp32-owt`, 169M, L 1024)
as a frozen denoiser for mamba2pd's samplers: ReMDM's own benchmark (arXiv 2503.00307: OWT unconditional generation,
5,000 samples, top-p 0.9, MAUVE / Gen PPL / entropy), docs/13 2026-12-03.

Row salt. The sampler's noise is a hash of a row's tokens and the seed (sampler._row_key), so unconditional rows, which
all start as the same all-mask row, would decode identically. Each row therefore carries `salt` leading positions that
hold a row id (written as a one-token "prompt", scripts/remdm_owt/make_owt_sets.py); the adapter drops them before the
model's forward, so the model sees exactly the 1,024 generated positions, and returns them one-hot (committed, never in
the sampler's generated region). The scorer drops them too.

flash_attn. The checkpoint's code imports flash_attn only for its rotary embedding; when the package is missing, an
equivalent PyTorch rotary (non-interleaved, applied to q and k in place) is registered under that name first.
"""
from __future__ import annotations

import sys
import types
from typing import Callable, Optional

import torch
import torch.nn as nn

from mamba2pd.llada_adapter import subs_from_logits

DEFAULT_MODEL = "kuleshov-group/mdlm-no_flashattn-fp32-owt"
MASK_ID = 50257


def _apply_rotary_emb_qkv_(qkv, cos, sin, *args, **kwargs):
    """flash_attn.layers.rotary.apply_rotary_emb_qkv_ for qkv [b, s, 3, h, d] and cos / sin [s, r / 2] (non-interleaved)."""
    r = cos.shape[-1] * 2
    c, s = cos[None, :, None, :].to(qkv.dtype), sin[None, :, None, :].to(qkv.dtype)
    for i in (0, 1):
        x = qkv[:, :, i, :, :r]
        x1, x2 = x[..., : r // 2], x[..., r // 2:]
        qkv[:, :, i, :, :r] = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return qkv


def _ensure_flash_attn_rotary():
    try:
        import flash_attn.layers.rotary  # noqa: F401
        return False
    except Exception:
        fa = types.ModuleType("flash_attn")
        layers = types.ModuleType("flash_attn.layers")
        rot = types.ModuleType("flash_attn.layers.rotary")
        rot.apply_rotary_emb_qkv_ = _apply_rotary_emb_qkv_
        fa.layers, layers.rotary = layers, rot
        sys.modules.update({"flash_attn": fa, "flash_attn.layers": layers, "flash_attn.layers.rotary": rot})
        return True


class FrozenMDLM(nn.Module):
    takes_masked_fraction = True

    def __init__(self, model, salt: int = 1, mask_id: int = MASK_ID, row_chunk: int = 32):
        super().__init__()
        self.model = model.eval()
        self.salt, self.mask_index, self.row_chunk = int(salt), int(mask_id), int(row_chunk)
        self.d_model = int(getattr(model.config, "hidden_dim", 768))
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def forward(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        outs = []
        k = self.salt
        for s in range(0, x.shape[0], self.row_chunk):
            xb = x[s:s + self.row_chunk]
            body = xb[:, k:]
            logits = self.model(input_ids=body, timesteps=torch.zeros(body.shape[0], device=body.device))
            if isinstance(logits, tuple):
                logits = logits[0]
            lp = subs_from_logits(logits, body, self.mask_index)
            if k:
                head = torch.full((xb.shape[0], k, lp.shape[-1]), -torch.inf, device=lp.device, dtype=lp.dtype)
                head.scatter_(2, xb[:, :k, None], 0.0)
                lp = torch.cat([head, lp], dim=1)
            outs.append(lp)
        return torch.cat(outs, dim=0)


def load_frozen_mdlm(path: str = DEFAULT_MODEL, salt: int = 1, device: Optional[str] = None) -> FrozenMDLM:
    from transformers import AutoModelForMaskedLM
    stub = _ensure_flash_attn_rotary()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForMaskedLM.from_pretrained(path, trust_remote_code=True).to(device)
    m = FrozenMDLM(model, salt=salt)
    m.rotary_stub = stub
    return m


def build_handle(model: FrozenMDLM, name: str, length: int, log: Callable = print):
    """The `common.ModelHandle` for MDLM-OWT (GPT-2 tokenizer; Gen PPL is computed by scripts/remdm_owt/score_owt.py)."""
    from transformers import AutoTokenizer

    from mamba2pd.common import ModelHandle
    tok = AutoTokenizer.from_pretrained("gpt2")
    if getattr(model, "rotary_stub", False):
        log("flash_attn not installed: MDLM uses the PyTorch rotary embedding of mdlm_adapter")

    def decode(tokens):
        return tok.batch_decode([row[model.salt:] for row in tokens], skip_special_tokens=False)

    def encode(text):
        return tok(text)["input_ids"]

    return ModelHandle(name=name, mask_index=model.mask_index, length=length, device=str(model.device), d_model=model.d_model,
                       forward_plain=model, forward_aux=None, decode=decode, encode=encode, gen_ppl=None, model=model)
