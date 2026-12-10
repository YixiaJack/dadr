# Pre-registration record

This folder is the log promised in the paper. Before each set of decoders was decoded, its comparisons and their
decision criteria were written into `docs/13-llada-base.md` of our development repository and committed. This folder
contains:

- `rules/`: each such section, verbatim, as of its commit (original language Chinese; cluster paths shortened).
- `rules_index.json`: commit hashes and times.
- `queue/`: the job-queue snapshots that show when each decoder was queued.

## Where the times come from

- **Commit time.** The git author and committer time of each commit (identical for every commit here). Git times are
  set by the committer's machine, so they are self-reported.
- **On GitHub by.** The server time of the earliest GitHub push event showing the commit on the remote: either the push
  that contained it, or a later push whose base already included it. GitHub records this time, not us. The development
  repository is private; the full hashes are given so that the record can be checked against it.
- **Queued and started.** The modification times of the queue files and the start lines of the job logs on our cluster,
  converted to UTC. Decoding of the main comparison was gated by a file (`MAIN_READY`) that the workers wait for. A log
  start time is the start of the last attempt of a shard (preempted attempts overwrite their log), so it is an upper
  bound on the first start. The lower bound is the later of the gate time and the time the decoder was added to the
  queue.

All times are UTC.

## Rule commits

| # | Commit | Commit time | On GitHub by | What it fixed |
|---|---|---|---|---|
| 01 | `2505e6e` | 11-27 09:45:44 | 11-27 12:09:51 | MAUVE rules for the first LLaDA continuation comparisons. The Random 8 and DUS post-filter samples reused in Table 1 were decoded under this plan |
| 02 | `cef356f` | 12-02 07:32:11 | 12-02 07:32:15 | Human-likeness round: truncation and revision variants (samples of pilot round r1) |
| 03 | `a4dd31a` | 12-02 08:38:31 | 12-02 08:38:34 | Main-comparison baselines (random order, DUS, DAD, ReMDM-loop, ReMDM-cap). Rule R1 with its automatic-metric clauses: MAUVE difference > seed spread on ≥ 2/3 seeds, rep-4 ≤ +0.01, Self-BLEU-4 ≤ +0.005, against DUS and ReMDM-loop |
| 04 | `03962d4` | 12-02 09:07:59 | 12-02 09:08:02 | After pilot r1: the blind judge becomes the primary measure, and any "better" claim needs the 95% interval of the win rate above 50%. Every arm also runs at T 0.9 |
| 05 | `05af994` | 12-02 09:10:53 | 12-02 09:10:57 | After pilot r2: arm `rcAe` (DADR-96) added to the main comparison, and R1 is tested for it |
| 06 | `3214885` | 12-02 09:49:51 | 12-02 09:49:54 | Coherence round (development round r3, four judged comparisons). Qwen2.5-7B autoregressive reference, report-only: `qwen7b` vs `rcA`, `qwen7b` vs human |
| 07 | `0fcf442` | 12-03 06:49:32 | 12-03 06:49:35 | Main comparison, three seeds, moved to a common T 0.9 with the rules unchanged |
| 08 | `00e35b9` | 12-03 07:24:54 | 12-03 07:24:57 | Four baselines added before decoding (ReMDM-confidence, CaRE-entropy, KLASS, bisection). R1 must also hold against the strongest of them |
| 09 | `a5176c8` | 12-03 09:51:49 | 12-03 10:01:23 | R2–R4 (revision variants) and the entropy-matched arms withdrawn before being judged (owner's decision) |
| 10 | `b2c2dfc` | 12-03 10:46:19 | 12-03 10:47:33 | DAD-96 at T 0.9 re-queued for the DADR vs DAD-96 judge comparison |
| 11 | `a787956` | 12-05 08:33:32 | 12-05 09:23:15 | Dependence budget: arm, calibration procedure and judge rules (DADR vs budget, DAD-96 vs budget) |
| 12 | `f4bc165` | 12-05 09:24:23 | 12-05 09:24:26 | Budget calibration result (ε 0.062) and release of its main decoding |

## Comparisons in Table 1

| Comparison | Rule | When the samples were decoded | Notes |
|---|---|---|---|
| DADR-96 vs ReMDM-loop, vs DUS post-filter | 03, 04, 05, 07 | Main gate created 12-03 06:49:35. First DADR shard started 06:49:37; ReMDM-loop started 07:04:50 | DUS samples reused (see below) |
| DADR-96 vs Random 8 | 03, 04, 07 | Reused | Random 8 and DUS at T 0.9 have exactly the flags of the Nov-27 runs `rand8` / `dusf8`. Those runs started 11-27 09:55:59 (DUS) and 10:20:13 (Random 8). The queued duplicates `rand8e-T0.9` / `dusf8e-T0.9` were removed on 12-03 at 07:55:58 (`queue/main_queue_before_dedup.txt`). Judge results did not exist on 11-27 |
| DADR-96 vs KLASS, bisection, ReMDM-confidence, CaRE-entropy | 08 | Added to the queue 12-03 07:25:53, one minute after rule 08. First starts 08:10 to 09:01 | — |
| DADR-96 vs DAD-96 | 03, 04, 07, 10 | In the main queue from the gate, withdrawn 09:44:24, re-queued 10:41:16, first start 10:42:49 | DAD-96 was a registered baseline from rule 03. The re-queue preceded its note (10) by five minutes |
| DADR-96 vs dependence budget, DAD-96 vs budget | 11, 12 | Calibration first start 12-05 08:34:01. Main gate 09:23:55, first main start 09:23:58 | The calibration grid differs from the registered one (0.1 already gave 79 passes, so smaller ε were tried). The procedure (interpolate to about 96 passes) was fixed in 11. Rule 11 appears on GitHub before the main decoding but after calibration started |
| Qwen2.5-7B reference | 06 | Queued 12-02 09:51:19 | **Deviation:** registered against `rcA` (DADR at T 0.95), judged against `rcAe-T0.9` seed 1, after the main comparison had moved to T 0.9. Qwen vs human was judged as registered |
| Human reference | none | — | **Not registered:** DADR vs human was added in judge round 9 as a reference |

Pilot rounds r1–r2 (App. B) used samples of rule 02 and were not themselves pre-registered: they are why the judge
became primary (rule 04). Development round r3 was registered in rule 06.

## Outcomes against the rules

- **Judge criterion** (interval above 50%, 120 pairs pooled over three seeds): met against all seven baselines (83–92%),
  against DAD-96 (77/120 = 64% [55, 72]) and against the dependence budget (97/120 = 81% [73, 87]). DAD-96 vs the budget
  is 87/120 = 73% [64, 80].
- **R1 automatic-metric clauses** (`scripts/llada/compare_seeds.py` on `data/results/llada/cont_dev`):

  | Against | MAUVE clause | rep-4 clause | Self-BLEU-4 clause |
  |---|---|---|---|
  | DUS post-filter | fails (+0.006, spread 0.041) | passes | fails (+0.0147) |
  | ReMDM-loop | passes (+0.078, 3/3 seeds) | passes | fails (+0.0206) |
  | Strongest added by MAUVE (KLASS) | fails (+0.048, spread 0.073) | passes | fails (+0.0217) |
  | Strongest added by judge (CaRE-entropy) | passes (+0.088, 3/3 seeds) | passes | fails (+0.0077) |

  R1 as a whole therefore does not hold. The paper reports this and does not claim equal diversity.

## Queue snapshots (`queue/`)

| File | Written (UTC) | Contents |
|---|---|---|
| `main_queue_before_reorder.txt` | 12-03 07:15:00 | Main queue as released (DADR, DAD-96, ReMDM-loop, revision variants; no added baselines) |
| `main_queue_before_newbase.txt` | 12-03 07:25:53 | Copy taken just before the four added baselines were appended |
| `main_queue_before_dedup.txt` | 12-03 07:55:58 | Still contains the duplicate `rand8e-T0.9` / `dusf8e-T0.9` items |
| `main_queue_before_rl_trim_20261203.txt` | 12-03 09:44:24 | Before the withdrawal of rule 09 |
| `main_queue_before_c96e_20261203.txt`, `main_queue.txt` | 12-03 10:41:16 | Before and after re-queueing DAD-96 |
| `budget_queue_cal.txt`, `budget_queue_main.txt` | 12-05 08:52:01, 09:23:55 | Dependence budget calibration and main shards |
| `coherence_queue_ar.txt` | 12-02 09:51:19 | Qwen2.5-7B reference |
| `nov27_queue_cmp1.txt`, `nov27_queue_cmp2.txt` | 11-27 09:49:13–14 | The Nov-27 runs that produced the reused Random 8 and DUS samples |

Arm names: `rcAe-T0.9` = DADR-96, `C96e-T0.9` = DAD-96, `dusf8` = DUS post-filter, `rand8` = Random 8,
`remdmL` / `remdmLc` / `remdmLh` = ReMDM-loop / ReMDM-confidence / CaRE-entropy, `klass8` = KLASS, `bisect8` = bisection,
`bud0.062` = dependence budget, `rule C` = DAD. A queue item `cont_dev_s<k>__<arm>` is shard k (of 8) of the 500 prompts.
