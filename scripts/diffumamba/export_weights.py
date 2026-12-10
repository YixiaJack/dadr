"""Export the weights of a src/diffumamba training checkpoint as a small inference file: the EMA weights (or the
raw ones with --raw) in bf16, plus the resolved config and the step, without optimizer / scheduler / RNG state.
~580 MB for the 290M model instead of 4.6 GB, for sharing, downloading and the controller pipeline.

    PYTHONPATH=src python scripts/diffumamba/export_weights.py RUN_DIR/final.pt OUT.pt [--raw] [--fp32]

The file loads back with `diffumamba.evaluate.load_model` and the controller adapter (they read state["model"]
and, when present, state["ema"]; an exported file carries the chosen weights under "model" and no "ema").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--raw", action="store_true", help="export the raw weights instead of the EMA shadow")
    ap.add_argument("--fp32", action="store_true", help="keep fp32 instead of bf16")
    args = ap.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    weights = dict(state["model"])
    source = "raw"
    if not args.raw and state.get("ema") and state["ema"].get("shadow"):
        shadow = state["ema"]["shadow"]
        missing = [k for k in shadow if k not in weights]
        if missing:
            raise SystemExit(f"EMA shadow has {len(missing)} keys not in the model: {missing[:3]}")
        for k, v in shadow.items():
            weights[k] = v
        source = "ema"
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    weights = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in weights.items()}
    payload = {
        "model": weights,
        "step": int(state.get("step", -1)),
        "config": state.get("config"),
        "weights": source,
        "dtype": str(dtype).replace("torch.", ""),
        "exported_from": str(Path(args.checkpoint).resolve()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    n = sum(v.numel() for v in weights.values() if v.is_floating_point())
    print(json.dumps({"out": str(out), "step": payload["step"], "weights": source, "dtype": payload["dtype"],
                      "parameters": n, "bytes": out.stat().st_size}))


if __name__ == "__main__":
    main()
