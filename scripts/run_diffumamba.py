"""Decode one sealed prompt set with one decoder on our frozen DiffuMamba-290M (App. F of the paper).

    python scripts/run_diffumamba.py --list
    python scripts/run_diffumamba.py --ckpt <final.pt> --set sealed_A --seed 0 --decoder dadr96

Prompts are data/prompts/diffumamba/<set>/sealed_s<seed>.jsonl: each seed has its own 1,000 prompts (256 GPT-2 tokens),
and the decoder writes 768 tokens. --ckpt is a checkpoint written by src/diffumamba/train.py with the configuration
configs/diffumamba/dclm_290m_diffumamba.json (its resolved_config.json must sit next to it); the EMA weights are used.
Score a finished set with:
    python -m mamba2pd.quality --dirs <out>/s0 <out>/s1 <out>/s2 --arms random8 dus dad96 dadr96 dadr48 --ref random8 \\
        --gold human --prefix-len 256 --mauve --out <out>/quality.json
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COST = ROOT / "data" / "cost_model" / "ablation_models.json"   # 'distance+entropies' = the probe fit of Eq. (2)
DAD = (f"--policy acceptance_cost --acceptance-selection greedy --order-model {COST} --ib-model distance+entropies "
       "--rate-schedule power --sched-gamma 1.5 --rep-defer 4")

# name: (flags, temperature, dump per-pass commit positions, run name in data/results/diffumamba)
DECODERS = {
    "human": ("--gold --budget 96", 0.9, False, "gold"),
    "random8": ("--policy random_order --p 8 --budget 96", 0.9, False, "random8"),
    "dus": ("--policy dus_filter --p 8 --budget 96", 0.9, True, "dusf8"),
    "dad96": (f"{DAD} --p 8 --budget 96", 0.95, True, "fullrdpow1.5_T0.95"),
    "dadr96": (f"{DAD} --p 16 --budget 48 --gibbs-passes 12 --gibbs-sweeps 4 --gibbs-rep-guard 4", 0.95, True,
               "fullrdpow1.5_p16_g12x4r_T0.95"),
    "dadr48": (f"{DAD} --p 32 --budget 24 --gibbs-passes 8 --gibbs-sweeps 3 --gibbs-rep-guard 4 --gibbs-temperature 0.98",
               0.95, True, "fullrdpow1.5_p32_g8x3rt0.98_T0.95"),
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", help="DiffuMamba checkpoint (final.pt)")
    p.add_argument("--set", default="sealed_A", choices=["sealed_A", "sealed_B"])
    p.add_argument("--seed", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--decoder", help="decoder name (see --list)")
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "diffumamba"))
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        for k, (flags, t, _, run_name) in DECODERS.items():
            print(f"{k:8s} [{run_name}] T={t} {flags.replace(str(ROOT) + os.sep, '')}")
        return 0
    if not a.ckpt or a.decoder not in DECODERS:
        p.error(f"--ckpt and --decoder (one of {sorted(DECODERS)}) are required")
    flags, temp, dump, _ = DECODERS[a.decoder]
    prompts = ROOT / "data" / "prompts" / "diffumamba" / a.set / f"sealed_s{a.seed}.jsonl"
    out = Path(a.out_dir) / a.set / f"s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "mamba2pd.eval", "--diffumamba-ckpt", a.ckpt, "--prompts", str(prompts),
           "--prefix-len", "256", "--length", "1024", "--n-samples", str(a.n), "--batch-size", str(a.batch_size),
           "--temperature", str(temp), "--top-p", "0.9", "--top-k", "4096", "--rank-noise", "0",
           "--seed", str(a.seed), "--sampling-seed", str(a.seed), "--continuous", "--no-gen-ppl", *flags.split()]
    if dump:
        cmd += ["--dump-commits", str(out / f"{a.decoder}.commits.jsonl")]
    cmd += ["--dump-samples", str(out / f"{a.decoder}.samples.jsonl"), "--json"]
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    with open(out / f"{a.decoder}.json", "w") as f:
        subprocess.run(cmd, check=True, stdout=f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
