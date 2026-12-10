"""Mamba2PD: adaptive parallel decoding for Mamba-backbone masked diffusion LMs.

Layout
  policy.py   commit policies (which masked positions to finalize at each denoising step)
  sampler.py  the sampling loop that applies a policy under a forward-pass budget
  eval.py     loads a DiffMamba/MDLM checkpoint, samples, scores with GPT-2 Large, prints JSON
"""
