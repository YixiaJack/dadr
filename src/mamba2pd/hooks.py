"""Forward hooks that expose the denoiser's hidden states to the controller (docs/01 Phase 2,
"Where the hook goes"). Works for the three backbones of Shiv's DiffMamba (github.com/shivnarainms22/DiffMamba;
checkpoints on HF as Shiv-22/diffmamba-checkpoints):

- dimamba (BiMamba-2): blocks at model.backbone.model.bimamba.backbone.layers[i]; each Block returns
  (mixer_out, residual) and the residual stream after the block is their sum; the bidirectional mixer
  is layers[i].mixer with .mamba_fwd / .mamba_rev (the reverse branch sees the flipped sequence, so its
  output is flipped back here) summed inside BiMambaWrapper.forward.
- hybrid: model.backbone.blocks[i] returns the residual stream directly; Mamba blocks own .mixer
  (a BiMambaWrapper), attention blocks do not; the last Mamba block provides the two branches.
- dit: model.backbone.blocks[i] returns the residual stream; no branches (h_fwd/h_bwd absent).
- diffumamba (src/diffumamba, our from-paper reproduction, wrapped by mamba2pd.diffumamba_adapter):
  model.backbone.blocks[i] is a DiffusionBlock returning the residual stream; a Mamba block's .mixer is a
  BidirectionalMamba2 with .forward_scan / .reverse_scan (the reverse one runs on the flipped sequence and
  is flipped back here); the last Mamba block provides the branches (DiffuTran has none).

`model` is the Lightning `Diffusion` module from the DiffMamba repo (model.backbone is the network,
model.noise the schedule) or a FrozenDiffuMamba (model.backbone is the DiffuMambaLM, called with the
masked fraction directly). Captured tensors are float32 copies made inside the hook; `pop()` returns
them and clears the buffer, so one forward -> one aux dict.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch


def _residual_stream(out):
    if isinstance(out, tuple):
        h, r = out[0], out[1] if len(out) > 1 else None
        return h.float() if r is None else h.float() + r.float()
    return out.float()


class AuxCapture:
    """Forward hooks on the last `n_last` blocks and on the two branches of the last bidirectional mixer.

    `enabled` gates every hook. The hooks are permanent for the model's lifetime, so a forward that does
    not want aux (the expert continuations, the oracle decode, every `handle.forward_plain` call) would
    otherwise still pay three block-residual additions and two bf16 -> float32 branch copies and leave
    the last set of float32 activations -- ~250 MB at B=16, L=1024, d=768 (these checkpoints) -- pinned
    in `_h` / `_fwd` / `_bwd` for as long as the run lasts. `paused()` turns them off around such a call."""

    def __init__(self, model, n_last: int = 3, kind: Optional[str] = None, capture_ssd: bool = False):
        self.model = model
        self.n_last = n_last
        self.enabled = True
        self.kind = kind or detect_kind(model)
        self._h: list[Optional[torch.Tensor]] = [None] * n_last
        self._fwd: Optional[torch.Tensor] = None
        self._bwd: Optional[torch.Tensor] = None
        self._ssd_in: list[Optional[torch.Tensor]] = [None, None]
        self.ssd_modules = None
        self._handles = []
        blocks, branches = resolve_modules(model, self.kind)
        last = blocks[-n_last:]
        for i, blk in enumerate(last):
            self._handles.append(blk.register_forward_hook(self._make_block_hook(i)))
        if branches is not None:
            fwd, rev = branches
            self._handles.append(fwd.register_forward_hook(self._fwd_hook))
            self._handles.append(rev.register_forward_hook(self._bwd_hook))
            if capture_ssd:
                # the SSD dual form (mamba2pd.ssd) needs each scan's in_proj output (z, xBC, dt) in that scan's
                # own coordinates; the reverse scan sees the flipped sequence
                if self.kind == "diffumamba":
                    rev = blocks[[i for i, b_ in enumerate(blocks) if getattr(b_, "kind", None) == "mamba"][-1]].mixer.reverse_scan
                mixers = [getattr(br, "mixer", br) for br in (fwd, rev)]
                need = ("in_proj", "conv1d", "A_log", "dt_bias", "d_ssm", "headdim", "nheads", "ngroups", "d_state")
                if all(hasattr(mx, a) for mx in mixers for a in need):   # a mamba_ssm Mamba2, not the CPU reference SSM
                    for d, mx in enumerate(mixers):
                        self._handles.append(mx.in_proj.register_forward_hook(self._make_ssd_hook(d)))
                    self.ssd_modules = tuple(mixers)
        self.has_branches = branches is not None
        self.has_ssd = self.ssd_modules is not None

    def _make_ssd_hook(self, d):
        def hook(_m, _inp, out):
            if not self.enabled:
                return
            self._ssd_in[d] = out.detach()
        return hook

    def _make_block_hook(self, i):
        def hook(_m, _inp, out):
            if not self.enabled:
                return
            self._h[i] = _residual_stream(out).detach()
        return hook

    def _fwd_hook(self, _m, _inp, out):
        if not self.enabled:
            return
        self._fwd = _branch_output(out).detach().float()

    def _bwd_hook(self, m, _inp, out):
        if not self.enabled:
            return
        b = _branch_output(out).detach().float()
        self._bwd = b if isinstance(m, torch.nn.Identity) else b.flip(1)   # reverse_tap is already in forward coordinates

    @contextmanager
    def paused(self):
        """Disable every hook for the duration of the block and drop whatever they had captured, so a
        hook-free forward costs nothing and pins nothing. Restores the previous state on the way out."""
        was = self.enabled
        self.enabled = False
        self._h = [None] * self.n_last
        self._fwd = self._bwd = None
        self._ssd_in = [None, None]
        try:
            yield self
        finally:
            self.enabled = was

    def pop(self) -> dict:
        if any(h is None for h in self._h):
            raise RuntimeError("AuxCapture.pop() called before a forward pass filled the hooks")
        aux = {"h": torch.stack(self._h, dim=2)}          # [B, L, n_last, d], oldest block first
        if self.has_branches and self._fwd is not None and self._bwd is not None:
            aux["h_fwd"] = self._fwd
            aux["h_bwd"] = self._bwd
        if self.ssd_modules is not None and all(t is not None for t in self._ssd_in):
            # in_proj outputs (reverse one in flipped coordinates); the modules themselves stay on `self.ssd_modules`
            # (aux holds tensors only: the trace recorder and the fake row-wise forward index / cat every value)
            aux["ssd_in_fwd"], aux["ssd_in_rev"] = self._ssd_in
        self._h = [None] * self.n_last
        self._fwd = self._bwd = None
        self._ssd_in = [None, None]
        return aux

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.remove()


def _branch_output(out):
    """A branch module returns its tensor, or (tensor, state) on the cached path."""
    return out[0] if isinstance(out, tuple) else out


def detect_kind(model) -> str:
    bb = model.backbone
    if type(bb).__name__ == "DiffuMambaLM" or (hasattr(bb, "time_embedding") and hasattr(bb, "blocks")
                                               and len(bb.blocks) > 0 and hasattr(bb.blocks[0], "kind")):
        return "diffumamba"
    if hasattr(bb, "model") and hasattr(getattr(bb, "model"), "bimamba"):
        return "dimamba"
    if hasattr(bb, "layer_types"):
        return "hybrid"
    if hasattr(bb, "blocks"):
        return "dit"
    raise ValueError(f"cannot detect backbone kind of {type(bb).__name__}")


def resolve_modules(model, kind: str):
    """Return (list of block modules in order, (forward-branch module, reverse-branch module) of the last
    bidirectional Mamba block, or None when the backbone has no Mamba block)."""
    bb = model.backbone
    if kind == "dimamba":
        layers = list(bb.model.bimamba.backbone.layers)
        m = layers[-1].mixer
        return layers, (m.mamba_fwd, m.mamba_rev)
    if kind == "hybrid":
        blocks = list(bb.blocks)
        for blk, kind_i in zip(reversed(blocks), reversed(list(bb.layer_types))):
            if kind_i == "mamba":
                return blocks, (blk.mixer.mamba_fwd, blk.mixer.mamba_rev)
        return blocks, None
    if kind == "diffumamba":
        blocks = list(bb.blocks)
        for blk in reversed(blocks):
            if getattr(blk, "kind", None) == "mamba":
                # the reverse branch is read at reverse_tap (already in forward coordinates, one call even when Block-AR
                # runs the reverse scan per segment); older modules without it fall back to the scan itself
                return blocks, (blk.mixer.forward_scan, getattr(blk.mixer, "reverse_tap", blk.mixer.reverse_scan))
        return blocks, None
    if kind == "dit":
        return list(bb.blocks), None
    raise ValueError(kind)


def make_forward(model, capture: Optional[AuxCapture] = None, pause: Optional[AuxCapture] = None):
    """The `forward(x, t)` callable the sampler expects, built from a Diffusion module. With a capture
    attached it returns (logp, aux); without it, plain logp (the benchmark path).

    `pause` is the capture whose hooks are on the model but must NOT fire during this forward. Passing
    `capture=None` only skips `pop()`: the hooks are registered on the modules, so they keep running and
    keep copying activations unless they are turned off (`common.build_model` passes the capture here
    for exactly this reason)."""
    def call(x, t):
        if getattr(model, "takes_masked_fraction", False):   # FrozenDiffuMamba: t is the corruption level
            return model(x, t)
        sigma = model.noise(t)[0]                             # MDLM: t -> sigma through the noise schedule
        return model.forward(x, sigma)

    def forward(x, t):
        if pause is not None:
            with pause.paused():
                return call(x, t)
        logp = call(x, t)
        if capture is None:
            return logp
        return logp, capture.pop()
    return forward
