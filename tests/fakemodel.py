"""A tiny deterministic stand-in for the frozen denoiser, for CPU tests of the sampling / labelling /
controller pipeline. It has the two properties the design relies on and the tests check:

1. Markov: the output is a function of the current partially committed sequence x alone.
2. Path matters: some positions ("hard", every 4th) predict a wrong token (a distractor) until a
   neighbouring position has been committed with its true token; committing a wrong token at a
   neighbour pushes its neighbours toward the distractor instead. So an early lock of a hard position
   is a false lock, and a false lock changes what careful decoding produces around it.

Output follows the SUBS convention of the real model: log-probs [B, L, V+1] with the mask column at
-1e6 and unmasked positions one-hot on their token. `aux` mimics mamba2pd.hooks: 'h' [B, L, 3, d]
(three "layers"), 'h_fwd' / 'h_bwd' [B, L, d] from a toy decaying scan in each direction.
"""
from __future__ import annotations

import torch

NEG = -1e6


class FakeDenoiser:
    def __init__(self, vocab: int = 16, length: int = 32, d: int = 8, seed: int = 0, window: int = 2,
                 with_aux: bool = True, row_offset: int = 0):
        self.V, self.L, self.d, self.window, self.with_aux = vocab, length, d, window, with_aux
        self.mask_index = vocab
        self.row_offset = row_offset
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.randn(vocab + 1, d, generator=g)
        self.noise = 0.05 * torch.randn(4096, length, vocab, generator=g)   # per-row fixed logit noise
        self.calls = 0

    # ---- the "data" ---------------------------------------------------------------------------
    def target(self, batch_size: int, offset: int = 0) -> torch.Tensor:
        """The true sequence of row r is deterministic in r (so prompts are reproducible)."""
        rows = torch.arange(batch_size) + offset + self.row_offset
        pos = torch.arange(self.L)
        return (rows.unsqueeze(1) * 7 + pos.unsqueeze(0) * 3 + (pos.unsqueeze(0) // 5)) % self.V

    def hard(self) -> torch.Tensor:
        return (torch.arange(self.L) % 4) == 3

    # ---- the "model" --------------------------------------------------------------------------
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        assert L == self.L
        tgt = self.target(B)
        committed = x != self.mask_index
        correct = committed & (x == tgt)
        wrong = committed & (x != tgt)
        # neighbourhood counts within the window (excluding self)
        def nb(m):
            m = m.float()
            out = torch.zeros_like(m)
            for k in range(1, self.window + 1):
                out[:, k:] += m[:, :-k]
                out[:, :-k] += m[:, k:]
            return out
        n_ok, n_bad = nb(correct), nb(wrong)
        rows = (torch.arange(B) + self.row_offset) % self.noise.shape[0]
        logit = self.noise[rows].clone()
        hard = self.hard().unsqueeze(0).expand(B, L)
        base_true = torch.where(hard, torch.full_like(n_ok, 0.3), torch.full_like(n_ok, 1.5))
        true_logit = base_true + 1.0 * n_ok - 0.6 * n_bad
        distractor = (tgt + 1) % self.V
        dis_logit = torch.where(hard, torch.full_like(true_logit, 0.8), torch.full_like(true_logit, -0.5)) + 0.7 * n_bad
        logit.scatter_add_(2, tgt.unsqueeze(-1), true_logit.unsqueeze(-1))
        logit.scatter_add_(2, distractor.unsqueeze(-1), dis_logit.unsqueeze(-1))
        # sharpen with the amount of context so late steps are confident
        frac = committed.float().mean(dim=1, keepdim=True).unsqueeze(-1)
        return logit * (1.0 + 3.0 * frac) * 2.0

    def __call__(self, x: torch.Tensor, t: torch.Tensor):
        self.calls += 1
        B, L = x.shape
        logit = self.logits(x)
        logits = torch.cat([logit, torch.full((B, L, 1), NEG)], dim=-1)   # mask column
        logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        unmasked = x != self.mask_index
        logp[unmasked] = NEG
        logp[unmasked, x[unmasked]] = 0.0
        if not self.with_aux:
            return logp
        return logp, self.aux(x)

    def aux(self, x: torch.Tensor) -> dict:
        h0 = self.emb[x]                       # [B, L, d]
        fwd = torch.zeros_like(h0)
        bwd = torch.zeros_like(h0)
        for i in range(self.L):
            fwd[:, i] = h0[:, i] + (0.5 * fwd[:, i - 1] if i > 0 else 0)
        for i in reversed(range(self.L)):
            bwd[:, i] = h0[:, i] + (0.5 * bwd[:, i + 1] if i < self.L - 1 else 0)
        h1 = fwd + bwd
        h2 = torch.tanh(h1)
        return {"h": torch.stack([h0, h1, h2], dim=2), "h_fwd": fwd, "h_bwd": bwd}

    def plain(self):
        """A forward that returns only logp (the benchmark path)."""
        def f(x, t):
            out = self(x, t)
            return out[0] if isinstance(out, tuple) else out
        return f
