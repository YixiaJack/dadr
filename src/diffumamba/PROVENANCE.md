# Provenance

`src/diffumamba/` is Qingyue Zhu's from-paper implementation of DiffuMamba (arXiv 2511.15927v4),
copied from https://github.com/Kairiszqy/diffusion-order at commit 521e75a (2026-09-20) on
2026-09-25. `tests/test_diffumamba_upstream.py` is its test file.

Unchanged: `model.py`, `diffusion.py`, `sampling.py`, `evaluate.py`, `evaluation.py`, `checkpoint.py`,
`config.py` (fields added only). The 2026-09-24 audit (docs/03) found these files faithful to the paper
(separate forward/reverse Mamba-2, 2x MLP per block, d_state 128 / headdim 32, t-conditioned adaLN-Zero,
Table 8 optimizer; the 0.5B/1.3B configs reproduce the paper's parameter counts).

Changed here, for the 25B-token reproduction (scripts/diffumamba/README.md has the reasoning):
- `data.py`: `TokenBlocks`, a pre-tokenized uint16 memmap read by block index — deterministic order, exact
  resume, a held-out validation file, no network in the training job. The streaming path is kept as is.
- `ema.py`: MDLM-style EMA warm-up, `decay_t = min(decay, (1 + n) / (10 + n))`, on by default
  (`train.ema_warmup`). Without it the 0.9999 EMA is 83% initialisation after 1,908 steps (docs/03).
- `train.py`: uses `TokenBlocks` when `data.local_train` ends in `.bin`; validation uses a fixed
  generator so the curve is comparable across evaluations; per-GPU throughput in the log.
