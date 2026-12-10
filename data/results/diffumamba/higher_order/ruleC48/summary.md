# Interference predictor validation

## Per decoder

| decoder | steps / row | commits / step | T(S) per step | T(S) per commit | est. total T per sequence | T(S) < T(R) | T(S) < T(G) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ruleC48 | 48.0 | 16.0 | 0.397 | 0.0192 | 19.05 ± 3.53 | 0.96 | nan |

## ruleC48

Set level (the decoder's own sets S): Spearman of the predicted cost with the true T(S), and within-state concordance of the predicted and true ordering of S / R / G:

| coefficients | Spearman C vs T | per pair | within-state concordance |
|---|---:|---:|---:|
| probe | +0.615 | +0.444 | 0.971 (n 374) |
| tuned_t25 | +0.614 | +0.449 | 0.971 (n 374) |

Higher-order factor T / (C_true / 2) (1 = the pairs explain the set): S median 0.73, R median 0.97; Spearman(C_true, T) +0.888

By progress: 0.0-0.2: |S| 9.4, T 0.085, T/commit 0.0084, budget used 0.00; 0.2-0.4: |S| 16.2, T 0.094, T/commit 0.0058, budget used 0.00; 0.4-0.6: |S| 19.4, T 0.102, T/commit 0.0053, budget used 0.00; 0.6-0.8: |S| 21.4, T 0.110, T/commit 0.0051, budget used 0.00; 0.8-1.0: |S| 23.2, T 2.063, T/commit 0.0887, budget used 0.00

Pair level (746655 pairs from random sources, 384 states):

| coefficients | Spearman | within distance bin | within state | recalibrated held-out R^2 | kappa |
|---|---:|---:|---:|---:|---:|
| probe | +0.699 | +0.396 | +0.692 | 0.639 | 1.12 |
| tuned_t25 | +0.694 | +0.399 | +0.683 | 0.563 | 0.70 |

Refits of the functional forms on these states (held-out R^2): distance 0.615, entropies 0.039, distance+entropies 0.651, distance+entropies+between 0.748

Higher order, set level: sum T / sum (C_true / 2) (1 = the pairs add up):

| set | sets | mean T | ratio | size 2-4 | size 5-8 | size 9-16 | size 17-32 | size 33+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 384 | 0.3970 | 0.898 [0.826, 0.982] | 1.08 (n 20) | 0.85 (n 29) | 0.83 (n 129) | 0.91 (n 206) |  |
| R | 384 | 3.2036 | 0.953 [0.923, 0.985] | 1.23 (n 20) | 0.89 (n 29) | 0.99 (n 129) | 0.95 (n 206) |  |

Higher order, chain terms: measured / pairwise-additive prediction by the number of earlier commits (1 = check of the estimator):

- R: 1 earlier: 0.932 [0.765, 1.105] (n 1536, mean 0.0280); 2 earlier: 0.819 [0.679, 0.995] (n 1536, mean 0.0288); 3-4 earlier: 0.939 [0.844, 1.051] (n 2952, mean 0.0743); 5-8 earlier: 1.019 [0.954, 1.087] (n 5580, mean 0.1398); 9-16 earlier: 0.952 [0.912, 0.993] (n 8828, mean 0.2516); 17-32 earlier: 0.951 [0.906, 1.003] (n 2948, mean 0.5473)
  - >= 2 earlier, by nearest earlier commit: d 1: 0.925 [0.883, 0.973] (n 1498); d 2: 1.032 [0.978, 1.091] (n 1195); d 3-4: 1.017 [0.949, 1.089] (n 1517); d 5-8: 1.118 [1.018, 1.228] (n 2090); d 9-16: 0.911 [0.833, 0.987] (n 2725); d 17-64: 0.888 [0.811, 0.948] (n 7092); d 65+: 0.823 [0.750, 0.902] (n 5727)
  - >= 2 earlier, sandwiched within 8: sandwiched: 0.901 [0.839, 0.969] (n 872, mean 1.4106); not_sandwiched: 0.981 [0.951, 1.014] (n 20972, mean 0.1739)
- S: 1 earlier: 1.295 [0.826, 1.637] (n 1536, mean 0.0025); 2 earlier: 0.859 [0.669, 0.985] (n 1536, mean 0.0042); 3-4 earlier: 0.891 [0.610, 1.261] (n 2952, mean 0.0085); 5-8 earlier: 0.895 [0.787, 0.998] (n 5580, mean 0.0153); 9-16 earlier: 0.904 [0.820, 1.013] (n 8828, mean 0.0300); 17-32 earlier: 0.871 [0.784, 0.995] (n 2948, mean 0.0760)
  - >= 2 earlier, by nearest earlier commit: d 1: 0.884 [0.744, 1.127] (n 225); d 2: 0.989 [0.747, 1.198] (n 236); d 3-4: 0.965 [0.853, 1.155] (n 402); d 5-8: 0.943 [0.737, 1.180] (n 828); d 9-16: 0.940 [0.803, 1.090] (n 1618); d 17-64: 0.776 [0.701, 0.855] (n 11309); d 65+: 0.756 [0.671, 0.845] (n 7226)
  - >= 2 earlier, sandwiched within 8: sandwiched: 1.008 [0.827, 1.247] (n 265, mean 0.6001); not_sandwiched: 0.853 [0.765, 0.953] (n 21579, mean 0.0207)

Behaviour: entropy committed 3.51 vs masked 5.60; nearest same-step neighbour 1: 0.02, 2: 0.01, 3-4: 0.03, 5-8: 0.04, 9-16: 0.10, 17+: 0.79
own_predicted_cost_share_by_distance: 1 0.33, 2 0.10, 3-4 0.08, 5-8 0.03, 9-16 0.02, 17-32 0.03, 33-64 0.05, 65+ 0.35
probe_predicted_cost_share_by_distance: 1 0.33, 2 0.10, 3-4 0.08, 5-8 0.03, 9-16 0.02, 17-32 0.03, 33-64 0.05, 65+ 0.35
