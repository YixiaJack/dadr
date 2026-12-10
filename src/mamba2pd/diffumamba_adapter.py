"""The frozen DiffuMamba base (src/diffumamba, our from-paper reproduction) behind the same interface the
controller pipeline uses for Shiv's MDLM checkpoints (`common.ModelHandle`).

What differs from the MDLM path and how it is bridged:
- The network is `diffumamba.model.DiffuMambaLM`, called as `model(input_ids, t, attention_mask)`; it takes
  the corruption level t directly (no noise schedule object, no sigma). The sampler passes t = the masked
  fraction of each row, which is exactly the training-time corruption probability and a function of the
  state, so the expert continuation stays Markov (docs/01 section 3.5 relies on this).
- The block returns the residual stream itself, and the two directions of the last Mamba block are the
  separate modules `mixer.forward_scan` / `mixer.reverse_scan` (the reverse one sees the flipped sequence);
  `mamba2pd.hooks` knows this layout as kind "diffumamba".
- Log-probabilities follow SUBS through `diffumamba.diffusion.subs_log_probs` (mask column at -inf,
  unmasked positions one-hot), the convention every policy and feature in this package expects.
- Generative perplexity is scored with GPT-2 Large using MDLM's accounting (tokens up to and including the
  first EOS, padding excluded), so numbers are comparable with docs/03 and with Shiv's checkpoints.
- bf16 autocast on CUDA, as in training and the paper's throughput protocol. `common.no_autocast()` still
  neutralises it for fp32 labels (the autocast class is looked up at call time).
"""
from __future__ import annotations

import os
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenDiffuMamba(nn.Module):
    """`forward(x, t)` -> SUBS log-probabilities [B, L, V] for the sampler; `.backbone` for the hooks."""

    takes_masked_fraction = True   # mamba2pd.hooks.make_forward: call (x, t) directly, no noise schedule

    def __init__(self, backbone, config, tokenizer, autocast: Optional[bool] = None):
        super().__init__()
        self.backbone = backbone.eval()
        self.config = config
        self.tokenizer = tokenizer
        self.mask_index = int(config.model.mask_token_id)
        self.eps = float(config.train.sampling_epsilon)
        self.length = int(config.data.sequence_length)
        self.d_model = int(config.model.d_model)
        dev = next(backbone.parameters()).device
        self.autocast = bool(dev.type == "cuda") if autocast is None else bool(autocast)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @torch.no_grad()
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        from diffumamba.diffusion import subs_log_probs

        from mamba2pd.sampler import block_time, sampling_config

        cfg = sampling_config()
        blockar = cfg.get("block_mode") == "blockar"
        if blockar:
            # Block-AR inference (docs/01 Phase 3): reverse scans inside each block, clean t on the committed blocks;
            # equals the cached block-wise computation at each row's current block (tests/test_blockar.py). With
            # block_time "row" the t input stays the row's masked fraction (a model fine-tuned with a scalar t).
            if cfg.get("block_time", "block") == "row":
                tt = t.reshape(x.shape[0]).to(device=x.device, dtype=torch.float32).clamp(self.eps, 1.0)
            else:
                tt = block_time(x, self.mask_index, self.eps)
            seg = (int(cfg["block_origin"]), int(cfg["block_len"]))
        else:
            tt = t.reshape(x.shape[0]).to(device=x.device, dtype=torch.float32).clamp(self.eps, 1.0)
        # `torch.amp.autocast` is resolved at call time on purpose: common.no_autocast() swaps it for a
        # disabled subclass while an fp32 expert forward runs
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.autocast and x.is_cuda) else _null()
        with ctx:
            logits = self.backbone(x, tt, reverse_segments=seg) if blockar else self.backbone(x, tt)
        return subs_log_probs(logits, x, self.mask_index)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def load_frozen_diffumamba(config_path: str, ckpt_path: str, device: str | torch.device, use_ema: bool = True) -> FrozenDiffuMamba:
    """Load a src/diffumamba checkpoint (train.py's latest.pt / step-*.pt / final.pt) with its EMA weights."""
    from diffumamba.config import load_config
    from diffumamba.data import build_tokenizer, validate_tokenizer
    from diffumamba.evaluate import load_model

    config = load_config(config_path)
    device = torch.device(device)
    net = load_model(config, ckpt_path, device, use_ema=use_ema)
    tokenizer = build_tokenizer(config.data)
    validate_tokenizer(tokenizer, config.model)
    frozen = FrozenDiffuMamba(net, config, tokenizer)
    # latest.pt is replaced by the trainer every save: say which step this process actually loaded, so traces and
    # evaluations that are meant to be paired can be checked against each other in the logs
    frozen.checkpoint_step = getattr(net, "checkpoint_step", None)
    print(f"DiffuMamba base {ckpt_path}: step {frozen.checkpoint_step}, ema={use_ema}", flush=True)
    return frozen


def default_config_path(ckpt_path: str) -> str:
    """train.py writes resolved_config.json next to its checkpoints."""
    return os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "resolved_config.json")


# ------------------------------------------------------------------------------------------------
# generative perplexity, MDLM's protocol (diffusion.py compute_generative_perplexity in Shiv's fork)
# ------------------------------------------------------------------------------------------------
def gen_ppl_nll_terms(logits: torch.Tensor, samples: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token NLL [B, T-1] and the MDLM token mask: every token that is not EOS, plus the first EOS
    of the row (so a sequence ending in EOS pays for its end and padding after it is ignored)."""
    nll = F.cross_entropy(logits[:, :-1].transpose(-1, -2).float(), samples[:, 1:], reduction="none")
    first_eos = (samples == eos_id).cumsum(-1) == 1
    token_mask = samples != eos_id
    weight = (first_eos[:, 1:] | token_mask[:, 1:]).float()
    return nll, weight


class GenPPLScorer:
    """exp(mean NLL) of texts under a causal LM (GPT-2 Large by default), loaded on first use."""

    def __init__(self, model_name: str = "gpt2-large", max_length: int = 1024, batch_size: int = 8,
                 device: str | torch.device = "cpu"):
        self.model_name, self.max_length, self.batch_size, self.device = model_name, int(max_length), int(batch_size), torch.device(device)
        self._model = None
        self._tok = None

    def _load(self):
        import transformers

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self._tok = transformers.AutoTokenizer.from_pretrained(self.model_name)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = transformers.AutoModelForCausalLM.from_pretrained(self.model_name).eval().to(self.device)

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> float:
        if self._model is None:
            self._load()
        total, weight = 0.0, 0.0
        for start in range(0, len(texts), self.batch_size):
            enc = self._tok(texts[start : start + self.batch_size], return_tensors="pt", return_token_type_ids=False,
                            return_attention_mask=True, truncation=True, padding=True, max_length=self.max_length)
            ids = enc["input_ids"].to(self.device)
            logits = self._model(ids, attention_mask=enc["attention_mask"].to(self.device))[0]
            nll, w = gen_ppl_nll_terms(logits, ids, int(self._tok.eos_token_id))
            total += float((nll * w).sum())
            weight += float(w.sum())
        return float(torch.exp(torch.tensor(total / max(weight, 1.0))))


def build_handle(model: FrozenDiffuMamba, name: str, length: int, want_aux: bool, gen_ppl_model: str = "gpt2-large",
                 gen_ppl_batch: int = 8, log: Callable = print, want_ssd: bool = False):
    """The `common.ModelHandle` for a loaded FrozenDiffuMamba."""
    from mamba2pd.common import ModelHandle
    from mamba2pd.hooks import AuxCapture, make_forward

    device = str(model.device)
    capture = None
    forward_aux = None
    if want_aux or want_ssd:
        capture = AuxCapture(model, capture_ssd=want_ssd)
        forward_aux = make_forward(model, capture)
        log(f"hidden-state hooks attached ({capture.kind}, branches={capture.has_branches}, ssd={capture.has_ssd})")
    forward_plain = make_forward(model, None, pause=capture)
    tok = model.tokenizer
    scorer = GenPPLScorer(gen_ppl_model, max_length=model.length, batch_size=gen_ppl_batch, device=device)

    def decode(tokens):
        return tok.batch_decode(tokens)

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    return ModelHandle(name=name, mask_index=model.mask_index, length=length, device=device, d_model=model.d_model,
                       forward_plain=forward_plain, forward_aux=forward_aux, decode=decode, encode=encode,
                       gen_ppl=scorer, model=model, capture=capture)
