"""LLaDA-8B-Instruct as the frozen base (from 2026-11-24 every experiment runs on it; docs/13).

`FrozenLLaDA.forward(x, t)` returns SUBS log-probabilities [B, L, V] in the convention the samplers and policies use:
the mask column is -inf, and every committed position is one-hot on its token. LLaDA takes no time input, so `t` is
ignored. Rows are laid out as [left padding][prompt][generation region]; the leading run of `pad_id` tokens is hidden
from attention (LLaDA's own batched generation does the same), so a prompt's left padding does not change its output.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

import torch
from torch import nn

MASK_ID = 126336          # LLaDA's [MASK]
EOS_ID = 126081           # <|endoftext|>, also LLaDA-Instruct's padding of the generation region
EOT_ID = 126348           # <|eot_id|>
DEFAULT_MODEL = os.environ.get("LLADA_MODEL", "GSAI-ML/LLaDA-8B-Instruct")


def subs_from_logits(logits: torch.Tensor, x: torch.Tensor, mask_id: int = MASK_ID) -> torch.Tensor:
    """log_softmax over the vocabulary with the mask column removed; committed positions one-hot on their token."""
    lp = torch.log_softmax(logits.float().index_fill(-1, torch.tensor([mask_id], device=logits.device), -torch.inf), dim=-1)
    obs = x.ne(mask_id)
    if bool(obs.any()):
        lp[obs] = -torch.inf
        lp[obs, x[obs]] = 0.0
    return lp


def leading_pad_mask(x: torch.Tensor, pad_id: int) -> torch.Tensor:
    """[B, L] bool: the leading run of `pad_id` tokens of each row (the left padding of its prompt)."""
    return x.eq(pad_id).long().cumprod(dim=1).bool()


class FrozenLLaDA(nn.Module):
    takes_masked_fraction = True   # mamba2pd.hooks.make_forward: call (x, t) directly

    def __init__(self, model, tokenizer, pad_id: int = EOS_ID, mask_id: int = MASK_ID, row_chunk: int = 8):
        super().__init__()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.pad_id, self.mask_index, self.row_chunk = int(pad_id), int(mask_id), int(row_chunk)
        self.d_model = int(getattr(model.config, "d_model", getattr(model.config, "hidden_size", 4096)))
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def forward(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        outs = []
        for s in range(0, x.shape[0], self.row_chunk):      # bounds the float32 [rows, L, V] peak
            xb = x[s:s + self.row_chunk]
            lead = leading_pad_mask(xb, self.pad_id)
            attn = (~lead).long() if bool(lead.any()) else None
            logits = self.model(xb, attention_mask=attn).logits
            outs.append(subs_from_logits(logits, xb, self.mask_index))
        return torch.cat(outs, dim=0)


def load_frozen_llada(path: str = DEFAULT_MODEL, device: Optional[str] = None, dtype=torch.bfloat16) -> FrozenLLaDA:
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=dtype).to(device)
    return FrozenLLaDA(model, tok)


def build_handle(model: FrozenLLaDA, name: str, length: int, log: Callable = print):
    """The `common.ModelHandle` for LLaDA. No hidden-state hooks and no GPT-2 Gen PPL: the tasks are scored by their
    answers (scripts/llada/score_tasks.py)."""
    from mamba2pd.common import ModelHandle
    tok = model.tokenizer

    def decode(tokens):
        return tok.batch_decode(tokens, skip_special_tokens=False)

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    return ModelHandle(name=name, mask_index=model.mask_index, length=length, device=str(model.device), d_model=model.d_model,
                       forward_plain=model, forward_aux=None, decode=decode, encode=encode, gen_ppl=None, model=model)
