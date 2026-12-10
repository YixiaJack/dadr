# Draft Far Apart, Then Revise: Dependence-Aware Decoding for Sampling Text from Masked Diffusion Language Models

Yixia Yu\*, Qingyue Zhu\*, Shengjie Wang (NYU Shanghai). \* Equal contribution.

Code and data for the paper (arXiv link to be added). It contains:

- **DAD** (dependence-aware draft): each pass greedily picks the positions to commit under a pairwise cost model of
  within-pass dependence, which falls with distance and grows with the entropy of both positions.
- **DADR**: DAD followed by spaced revision. Each revision pass remasks every k-th token and redraws it, behind a 4-gram
  repetition guard.
- Every baseline of the paper, implemented in the same sampler.
- Scoring scripts, the blind-judge pipeline, the dependence probes, the figure script and the DiffuMamba-290M model code.
- The prompts, the fitted cost model, all judge packets and verdicts, and the score files behind every table and figure.

No model is trained for decoding: the cost model is fitted once to counterfactual measurements on DiffuMamba-290M, and
those same coefficients are used unchanged on LLaDA-8B.

## Install

```bash
pip install -r requirements.txt     # torch 2.5.1 / CUDA 12.1 were used; mamba-ssm is needed only for DiffuMamba
export PYTHONPATH=$PWD/src
```

LLaDA-8B-Base and LLaDA-8B-Instruct are downloaded from the Hugging Face Hub (`GSAI-ML/LLaDA-8B-Base`,
`GSAI-ML/LLaDA-8B-Instruct`), as is GPT-2 Large, which is used for Gen PPL and MAUVE features.

## Quick start

```bash
python scripts/run_llada.py --list                                    # decoder names and their exact flags
python scripts/run_llada.py --set cont_dev --decoder dadr96 --seed 0  # DADR-96 on the 500 development prompts
python scripts/run_llada.py --set cont_dev --decoder human            # score the human continuations
python scripts/llada/compare_seeds.py --dir runs/llada/cont_dev --arms dadr96 dus --seeds 0 1 2 --pairs dadr96:dus
```

The decoder itself is `mamba2pd.sampler.sample_continuous` together with the `acceptance_cost` policy in
`mamba2pd.policy`. `python -m mamba2pd.eval --help` lists every option. A CPU smoke test that needs no model download:

```bash
python -m mamba2pd.eval --fake --fake-length 48 --fake-vocab 16 --prefix-len 0 --n-samples 4 --batch-size 2 \
  --temperature 0.9 --top-p 0.9 --no-gen-ppl --json --continuous \
  --policy acceptance_cost --acceptance-selection greedy --p 8 --order-model data/cost_model/order_probe.json \
  --ib-model distance+entropies --rate-schedule power --sched-gamma 1.5 --rep-defer 4 --budget 4 \
  --gibbs-passes 2 --gibbs-sweeps 2 --gibbs-rep-guard 4
```

## Decoders

Continuation on LLaDA-8B-Base: 256-token prompt, 768-token continuation, no semi-autoregressive blocks, temperature
0.9, top-p 0.9, top-k 4096, 96 passes. "Run name" is the file name used in `data/results` and `data/judge`.

| Paper | `--decoder` | Run name |
|---|---|---|
| DADR-96 (DAD-48 draft + 4 revision sweeps of 12 passes) | `dadr96` | `rcAe-T0.9` |
| DAD-96 | `dad96` | `C96e-T0.9` |
| DADR-48 (DAD-24 draft + 3 sweeps of 8, timed only) | `dadr48` | `rcB` |
| Dependence budget | `dependence_budget` | `bud0.062-T0.9` |
| DUS post-filter | `dus` | `dusf8` |
| Bisection order | `bisection` | `bisect8-T0.9` |
| Random 8 | `random8` | `rand8` |
| KLASS (random floor) | `klass` | `klass8-T0.9` |
| ReMDM-loop | `remdm_loop` | `remdmL-T0.9` |
| ReMDM-confidence | `remdm_conf` | `remdmLc-T0.9` |
| CaRE-entropy | `care_entropy` | `remdmLh-T0.9` |
| Top-8 confidence / Fast-dLLM τ 0.7, 0.9 / EB-Sampler γ 1, 4 (collapse screen) | `top8_conf`, `fastdllm0.7`, `fastdllm0.9`, `eb1`, `eb4` | `conf8`, `thr0.7`, `thr0.9`, `eb1`, `eb4` |
| Qwen2.5-7B (AR reference) | `scripts/llada/ar_continuation.py` | `qwen7b` |
| Human continuation | `human` | `gold` |

GSM8K on LLaDA-8B-Instruct (App. J): `--set gsm8k_dev` with `default`, `top4_conf`, `top8_conf`, `fastdllm0.7`,
`fastdllm0.9`, `eb2`, `eb1`, `dad48_draft`, `dadr48` and `dadr96` (greedy; confidence decoders use blocks of 32).

DiffuMamba-290M (App. F): `scripts/run_diffumamba.py` with `random8`, `dus`, `dad96`, `dadr96`, `dadr48` and `human`
on the two sealed prompt sets.

## Reproducing the paper

| Result | How |
|---|---|
| Table 1, Fig. 3a | `run_llada.py --set cont_dev` for each decoder and seeds 0, 1, 2; then `scripts/llada/compare_seeds.py`. Our score files: `data/results/llada/cont_dev/` |
| Blind judge (Table 1, Fig. 3b, App. A) | `scripts/llada/make_judge_packets.py` builds blinded packets and an answer key. Each packet was judged by a fresh Claude Opus 5.5 agent with the instructions in App. A. `scripts/llada/score_judge_packets.py` unblinds the verdicts. All packets, keys, verdicts and summaries: `data/judge/` |
| Decision rules and their timing (Sec. 5) | `preregistration/`: each rule as committed before decoding, commit and GitHub push times, queue snapshots, and the outcome of every rule |
| Dependence probe, cost model (Sec. 3, Fig. 2) | `scripts/bench/order_probe.py` on round-0 decoding traces of DiffuMamba recorded by `python -m mamba2pd.collect` (member `x8`, random order, 8 per pass). The fit: `data/cost_model/order_probe.json` (`pair_model["distance+entropies"]` = Eq. 2: intercept, 8 distance weights, a, b) |
| Spaced vs random masking (Sec. 6.4, Fig. 5), LLaDA indirect fit (App. D) | `scripts/bench/gibbs_block_probe.py`; outputs in `data/results/llada/block_probe/` |
| Joint vs pairwise effects (App. C) | `scripts/bench/interference_validate.py`; outputs in `data/results/diffumamba/higher_order/` |
| Wall-clock time (Sec. 6.5, App. E) | `run_llada.py --set cont_speed --no-dump --no-mauve` for every decoder in one job on one GPU; outputs in `data/results/llada/speed/` and `data/results/diffumamba/speed/` |
| Entropy matching (Sec. 6.2, App. G) | `run_llada.py --set cont_cal --temperature T` for T in 0.9–1.4 (writes `<decoder>-T<T>`), then `scripts/llada/calibrate_temperature.py`; output `data/results/llada/calibration.json` |
| Where each decoder writes (App. I) | `scripts/llada/analyze_commit_order.py` on the `.commits.jsonl` files; output in `data/results/llada/commit_order/` |
| GSM8K (App. J) | `run_llada.py --set gsm8k_dev` (and `gsm8k_test_s0..3` for the default decoder); outputs in `data/results/llada/gsm8k/` |
| DiffuMamba (App. F) | train with `torchrun --nproc_per_node <gpus> -m diffumamba.train --config configs/diffumamba/dclm_290m_diffumamba.json` (25B tokens) on DCLM prepared by `scripts/diffumamba/prep_dclm.py`; decode with `scripts/run_diffumamba.py`; score with `python -m mamba2pd.quality` and `scripts/diffumamba/paired_nll.py`. Our summaries: `data/results/diffumamba/sealed_{A,B}/` |
| Figures | `python scripts/figures/make_figs.py` writes `figs/*.pdf` from `data/` alone |

## Data

- `data/prompts/llada/`
  - `cont_dev`: 500 development prompts.
  - `cont_cal`: 128 calibration prompts.
  - `cont_speed`: the first 100 of `cont_dev`.
  - `gsm8k_*`: GSM8K prompts.
  - Each set has a `.meta.json` with the prompt slot and generation length.
  - The continuation prompts are the first 256 GPT-2 tokens of DCLM documents from shards held out from DiffuMamba
    training (`data/prompts/dclm_eval1000_p256.jsonl`), re-encoded for LLaDA by
    `scripts/llada/make_continuation_prompts.py`.
- `data/prompts/diffumamba/sealed_{A,B}/`: the two sealed DiffuMamba test sets, 1,000 prompts per seed.
- `data/cost_model/`
  - `order_probe.json`: the probe measurements and fits.
  - `ablation_models.json`: the same fit, plus distance-only and entropy-only variants.
- `data/judge/`
  - `r1`–`r2`: the pilot rounds of App. B.
  - `r3`: a development round of revision variants, none adopted.
  - `r4`–`r11`: the main rounds, 1,440 pairs.
  - Each round has the packets shown to the judge, the answer key (`key.json`), the verdicts and a summary.
- `data/results/`: score and summary files for every reported number.
- `data/traces/`: step traces used in Fig. 4.

Cluster paths inside the result files were shortened to `eval/...` and `dclm/...`. Decoded samples (about 6 MB per run)
and the DiffuMamba-290M checkpoint are not in this repository yet.

## Pre-registration

Every comparison was written down, with its decision rule, before the samples it depends on were decoded.
`preregistration/README.md` lists, for each comparison in Table 1:

- the rule, verbatim as committed;
- its commit time and the time GitHub received it;
- when the samples were queued and decoded;
- the outcome.

It also lists the deviations: reused Random 8 / DUS samples, the Qwen reference judged against a later variant of DADR,
and the human reference added during judging.

## Notes

- `src/diffumamba/` is Qingyue Zhu's from-paper implementation of DiffuMamba; see `src/diffumamba/PROVENANCE.md`.
- Code comments sometimes refer to internal notes (`docs/...`) and internal arm names (e.g. "rule C" for DAD, `rcA`
  and `rcB` for DADR); the notes are not part of this release.
- The `--mdlm` path in `mamba2pd.common` and the controller code imported by `mamba2pd.eval` come from earlier
  experiments and are not used in the paper.

## License

Code: MIT (see `LICENSE`). The prompts are derived from DCLM-baseline (CC BY 4.0) and GSM8K (MIT); the original
licenses apply to that text.

## Citation

```bibtex
@article{yu2026dadr,
  title  = {Draft Far Apart, Then Revise: Dependence-Aware Decoding for Sampling Text from Masked Diffusion Language Models},
  author = {Yu, Yixia and Zhu, Qingyue and Wang, Shengjie},
  year   = {2026},
  note   = {arXiv preprint, to appear}
}
```
