"""Decode one prompt set with one decoder on frozen LLaDA-8B, then score it.

The decoder names follow the paper; each maps to the exact flags of mamba2pd.eval used for the reported runs.

    python scripts/run_llada.py --list
    python scripts/run_llada.py --set cont_dev --decoder dadr96 --seed 0
    python scripts/run_llada.py --set cont_dev --decoder human          # score the human continuations
    python scripts/run_llada.py --set gsm8k_dev --decoder default

Prompt sets are data/prompts/llada/<set>.jsonl with <set>.meta.json (continuation: cont_dev, cont_cal, cont_speed;
GSM8K: gsm8k_dev, gsm8k_test_s0 ... gsm8k_test_s3). Continuation sets run on LLaDA-8B-Base and GSM8K sets on
LLaDA-8B-Instruct. Outputs go to <out-dir>/<set>/<decoder>[-s<seed>].{json,samples.jsonl,score.json}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "data" / "cost_model" / "order_probe.json"   # the cost model of Eq. (2), fitted on DiffuMamba-290M

# ---------------------------------------------------------------------------------------------- continuation
S90 = "--temperature 0.9 --top-p 0.9 --top-k 4096"
S95 = "--temperature 0.95 --top-p 0.9 --top-k 4096"
# DAD: incremental-cost greedy selection + power schedule (rho = 1.5) + 4-gram repetition deferral
DAD = (f"--policy acceptance_cost --acceptance-selection greedy --p 8 --order-model {PROBE} --ib-model distance+entropies "
       "--rate-schedule power --sched-gamma 1.5 --rep-defer 4")

# name: (flags, continuous batching, dump per-pass commit positions, run name in data/results)
CONT = {
    # ours (Table 1; DADR-48 is timed in the wall-clock appendix)
    "dadr96": (f"{DAD} --budget 48 --gibbs-passes 12 --gibbs-sweeps 4 --gibbs-rep-guard 4 --gibbs-temperature 0.9 "
               f"--gibbs-top-p 0.9 {S90}", True, True, "rcAe-T0.9"),
    "dad96": (f"{DAD} --budget 96 {S90}", True, True, "C96e-T0.9"),
    "dadr48": (f"{DAD} --budget 24 --gibbs-passes 8 --gibbs-sweeps 3 --gibbs-rep-guard 4 --gibbs-temperature 0.98 {S95}",
               True, True, "rcB"),
    # sampling-compatible baselines, 96 passes
    "dependence_budget": (f"--policy interference --order-model {PROBE} --ib-model distance+entropies --ib-priority random "
                          f"--ib-eps 0.062 --ib-kmin 1 --ib-kmax 64 --ib-cand 64 --rank-noise 1000000 --budget 400 {S90}",
                          True, True, "bud0.062-T0.9"),
    "dus": (f"--policy dus_filter --p 8 --budget 96 {S90}", True, True, "dusf8"),
    "bisection": (f"--policy bisect --p 8 --budget 96 {S90}", True, True, "bisect8-T0.9"),
    "random8": (f"--policy random_order --p 8 --budget 96 {S90}", True, True, "rand8"),
    "klass": ("--policy klass --tau 0.9 --tau-kl 0.01 --extras --floor-mode rate --floor-rate 8 --floor-by rank "
              f"--rank-noise 1000000 --budget 96 {S90}", False, False, "klass8-T0.9"),   # needs the previous step: static batches
    "remdm_loop": (f"--policy uniform --remdm loop --remdm-eta 0.02 --budget 96 {S90}", True, False, "remdmL-T0.9"),
    "remdm_conf": (f"--policy uniform --remdm loop --remdm-eta 0.02 --remdm-by conf --budget 96 {S90}", True, False,
                   "remdmLc-T0.9"),
    "care_entropy": (f"--policy uniform --remdm loop --remdm-eta 0.02 --remdm-by entropy --budget 96 {S90}", True, False,
                     "remdmLh-T0.9"),
    # confidence-based decoders screened in Sec. 6.1 (no semi-autoregressive blocks)
    "top8_conf": (f"--policy fixed --p 8 --budget 96 {S90} --rank-noise 0", True, True, "conf8"),
    "fastdllm0.7": (f"--policy threshold --tau 0.7 --budget 768 {S90}", True, True, "thr0.7"),
    "fastdllm0.9": (f"--policy threshold --tau 0.9 --budget 768 {S90}", True, True, "thr0.9"),
    "eb1": (f"--policy eb --eb-gamma 1 --budget 768 {S90}", True, True, "eb1"),
    "eb4": (f"--policy eb --eb-gamma 4 --budget 768 {S90}", True, True, "eb4"),
}

# ---------------------------------------------------------------------------------------------- GSM8K (App. J)
G = "--temperature 0 --rank-noise 0 --block-mode window --block-len 32"   # greedy, LLaDA's blocks of 32
GR = "--temperature 0 --rank-noise 0"                                     # greedy, no blocks
GSM8K = {
    "default": (f"--policy fixed --p 1 --budget 256 {G}", True, True, "conf1"),
    "top4_conf": (f"--policy fixed --p 4 --budget 64 {G}", True, True, "conf4"),
    "top8_conf": (f"--policy fixed --p 8 --budget 32 {G}", True, True, "conf8"),
    "fastdllm0.7": (f"--policy threshold --tau 0.7 --budget 256 {G}", True, True, "thr0.7"),
    "fastdllm0.9": (f"--policy threshold --tau 0.9 --budget 256 {G}", True, True, "thr0.9"),
    "eb2": (f"--policy eb --eb-gamma 2 --budget 256 {G}", True, True, "eb2"),
    "eb1": (f"--policy eb --eb-gamma 1 --budget 256 {G}", True, True, "eb1"),
    "dad48_draft": (f"{DAD} --budget 48 {GR}", True, True, "rcA0"),
    "dadr48": (f"{DAD} --budget 24 --gibbs-passes 8 --gibbs-sweeps 3 --gibbs-rep-guard 4 {GR}", True, True, "rcB"),
    "dadr96": (f"{DAD} --budget 48 --gibbs-passes 12 --gibbs-sweeps 4 --gibbs-rep-guard 4 {GR}", True, True, "rcA"),
}


def run(cmd: list[str], stdout=None) -> None:
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    subprocess.run(cmd, check=True, stdout=stdout)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", help="prompt set under --prompts-dir, e.g. cont_dev or gsm8k_dev")
    p.add_argument("--decoder", help="decoder name (see --list), or 'human' for the human continuations of a continuation set")
    p.add_argument("--seed", type=int, default=0, help="generation seed (the paper uses 0, 1, 2)")
    p.add_argument("--temperature", type=float, default=None,
                   help="override the sampling temperature (and, for dadr96, the revision temperature), as in the "
                        "entropy-matching runs; outputs are named <decoder>-T<temperature>")
    p.add_argument("--prompts-dir", default=str(ROOT / "data" / "prompts" / "llada"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "llada"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n", type=int, default=0, help="only the first n prompts (default: all)")
    p.add_argument("--no-mauve", action="store_true", help="skip MAUVE (for small smoke runs)")
    p.add_argument("--no-score", action="store_true", help="decode only")
    p.add_argument("--no-dump", action="store_true", help="do not write per-pass commit positions (the wall-clock runs)")
    p.add_argument("--list", action="store_true", help="print the decoder table and exit")
    a = p.parse_args()
    if a.list:
        for title, table in (("continuation (LLaDA-8B-Base)", CONT), ("GSM8K (LLaDA-8B-Instruct)", GSM8K)):
            print(f"# {title}")
            for k, (flags, cont, _, run_name) in table.items():
                shown = flags.replace(str(ROOT) + os.sep, "")
                print(f"{k:20s} [{run_name}] {shown}{' --continuous' if cont else ''}")
        return 0
    if not a.set or not a.decoder:
        p.error("--set and --decoder are required")

    prompts = Path(a.prompts_dir) / f"{a.set}.jsonl"
    meta_name = a.set.rsplit("_s", 1)[0] if a.set.startswith("gsm8k_test_s") else a.set
    meta = json.loads((Path(a.prompts_dir) / f"{meta_name}.meta.json").read_text())
    is_cont = meta["task"] == "continuation"
    model = "GSAI-ML/LLaDA-8B-Base" if is_cont else "GSAI-ML/LLaDA-8B-Instruct"
    slot = int(meta["slot"])
    gen = int(meta.get("gen_len", 256))
    out = Path(a.out_dir) / a.set
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    env_src = str(ROOT / "src")
    os.environ["PYTHONPATH"] = env_src + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")

    if a.decoder == "human":
        if not is_cont:
            p.error("'human' applies to continuation sets only")
        run([py, str(ROOT / "scripts/llada/score_continuation.py"), "--gold", "--prompts", str(prompts),
             "--out", str(out / "human.score.json")] + (["--no-mauve"] if a.no_mauve else []))
        return 0

    table = CONT if is_cont else GSM8K
    if a.decoder not in table:
        p.error(f"unknown decoder {a.decoder!r} for this set; choose from {sorted(table)}")
    flags, continuous, dump, _ = table[a.decoder]
    name = a.decoder
    if a.temperature is not None:
        t = f"{a.temperature:g}"
        flags = f"{flags} --temperature {t}"   # the last --temperature wins
        if a.decoder == "dadr96" and is_cont:
            flags = flags.replace("--gibbs-temperature 0.9", f"--gibbs-temperature {t}")
        name += f"-T{t}"
    name += f"-s{a.seed}" if a.seed else ""
    n_rows = sum(1 for line in open(prompts) if line.strip())
    n = min(a.n, n_rows) if a.n else n_rows
    samples = out / f"{name}.samples.jsonl"
    cmd = [py, "-m", "mamba2pd.eval", "--llada", model, "--prompts", str(prompts), "--prefix-len", str(slot),
           "--length", str(slot + gen), "--n-samples", str(n), "--batch-size", str(a.batch_size),
           "--seed", str(a.seed), "--sampling-seed", str(a.seed), *flags.split()]
    if continuous:
        cmd.append("--continuous")
        if dump and not a.no_dump:
            cmd += ["--dump-commits", str(out / f"{name}.commits.jsonl")]
    cmd += ["--no-gen-ppl", "--dump-samples", str(samples), "--json"]
    with open(out / f"{name}.json", "w") as f:
        run(cmd, stdout=f)
    if a.no_score:
        return 0
    if is_cont:
        run([py, str(ROOT / "scripts/llada/score_continuation.py"), "--samples", str(samples), "--prompts", str(prompts),
             "--prefix-len", str(slot), "--model", model, "--out", str(out / f"{name}.score.json")]
            + (["--no-mauve"] if a.no_mauve else []))
    else:
        run([py, str(ROOT / "scripts/llada/score_tasks.py"), "--samples", str(samples), "--prompts", str(prompts),
             "--prefix-len", str(slot), "--model", model, "--out", str(out / f"{name}.score.json")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
