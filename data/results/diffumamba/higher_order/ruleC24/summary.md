# Interference predictor validation

## Per decoder

| decoder | steps / row | commits / step | T(S) per step | T(S) per commit | est. total T per sequence | T(S) < T(R) | T(S) < T(G) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ruleC24 | 24.0 | 32.0 | 2.219 | 0.0531 | 53.25 ± 7.44 | 0.96 | nan |

## ruleC24

Set level (the decoder's own sets S): Spearman of the predicted cost with the true T(S), and within-state concordance of the predicted and true ordering of S / R / G:

| coefficients | Spearman C vs T | per pair | within-state concordance |
|---|---:|---:|---:|
| probe | +0.754 | +0.663 | 0.978 (n 367) |
| tuned_t25 | +0.757 | +0.666 | 0.978 (n 367) |

Higher-order factor T / (C_true / 2) (1 = the pairs explain the set): S median 0.78, R median 0.95; Spearman(C_true, T) +0.934

By progress: 0.0-0.2: |S| 19.6, T 0.345, T/commit 0.0190, budget used 0.00; 0.2-0.4: |S| 33.2, T 0.475, T/commit 0.0143, budget used 0.00; 0.4-0.6: |S| 38.9, T 0.546, T/commit 0.0140, budget used 0.00; 0.6-0.8: |S| 43.4, T 1.117, T/commit 0.0256, budget used 0.00; 0.8-1.0: |S| 46.3, T 12.735, T/commit 0.2726, budget used 0.00

Pair level (1503799 pairs from random sources, 384 states):

| coefficients | Spearman | within distance bin | within state | recalibrated held-out R^2 | kappa |
|---|---:|---:|---:|---:|---:|
| probe | +0.689 | +0.429 | +0.655 | 0.653 | 1.09 |
| tuned_t25 | +0.685 | +0.433 | +0.645 | 0.581 | 0.66 |

Refits of the functional forms on these states (held-out R^2): distance 0.610, entropies 0.054, distance+entropies 0.662, distance+entropies+between 0.756

Higher order, set level: sum T / sum (C_true / 2) (1 = the pairs add up):

| set | sets | mean T | ratio | size 2-4 | size 5-8 | size 9-16 | size 17-32 | size 33+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 384 | 2.2189 | 0.902 [0.855, 0.943] |  | 0.86 (n 19) | 0.77 (n 28) | 0.83 (n 121) | 0.91 (n 216) |
| R | 384 | 10.0954 | 0.936 [0.917, 0.955] |  | 0.88 (n 19) | 1.03 (n 28) | 0.96 (n 121) | 0.93 (n 216) |

Higher order, chain terms: measured / pairwise-additive prediction by the number of earlier commits (1 = check of the estimator):

- R: 1 earlier: 1.137 [0.740, 1.614] (n 1536, mean 0.0212); 2 earlier: 0.810 [0.628, 1.029] (n 1536, mean 0.0257); 3-4 earlier: 1.096 [0.938, 1.270] (n 3072, mean 0.0504); 5-8 earlier: 0.981 [0.909, 1.052] (n 5992, mean 0.1076); 9-16 earlier: 0.956 [0.917, 0.996] (n 11276, mean 0.1966); 17-32 earlier: 0.961 [0.937, 0.987] (n 18144, mean 0.4064); 33+ earlier: 0.887 [0.859, 0.917] (n 6732, mean 0.7492)
  - >= 2 earlier, by nearest earlier commit: d 1: 0.931 [0.907, 0.956] (n 5139); d 2: 0.967 [0.934, 1.000] (n 3345); d 3-4: 0.950 [0.913, 0.989] (n 4429); d 5-8: 0.954 [0.908, 1.003] (n 5298); d 9-16: 0.904 [0.854, 0.963] (n 6250); d 17-64: 0.800 [0.760, 0.841] (n 15668); d 65+: 0.768 [0.685, 0.855] (n 6623)
  - >= 2 earlier, sandwiched within 8: sandwiched: 0.889 [0.856, 0.924] (n 3115, mean 1.5397); not_sandwiched: 0.960 [0.939, 0.980] (n 43637, mean 0.2447)
- S: 1 earlier: 0.931 [0.813, 1.089] (n 1536, mean 0.0022); 2 earlier: 0.818 [0.707, 0.948] (n 1536, mean 0.0035); 3-4 earlier: 0.978 [0.738, 1.197] (n 3072, mean 0.0152); 5-8 earlier: 0.941 [0.815, 1.072] (n 5992, mean 0.0213); 9-16 earlier: 0.871 [0.790, 0.955] (n 11276, mean 0.0381); 17-32 earlier: 0.909 [0.855, 0.959] (n 18144, mean 0.0754); 33+ earlier: 0.911 [0.849, 0.972] (n 6732, mean 0.2121)
  - >= 2 earlier, by nearest earlier commit: d 1: 0.941 [0.871, 1.009] (n 1118); d 2: 0.880 [0.788, 0.990] (n 892); d 3-4: 1.032 [0.953, 1.125] (n 1652); d 5-8: 0.894 [0.814, 0.978] (n 2821); d 9-16: 0.823 [0.734, 0.931] (n 8238); d 17-64: 0.774 [0.731, 0.822] (n 24462); d 65+: 0.761 [0.696, 0.838] (n 7569)
  - >= 2 earlier, sandwiched within 8: sandwiched: 0.869 [0.788, 0.958] (n 936, mean 0.9456); not_sandwiched: 0.921 [0.870, 0.967] (n 45816, mean 0.0550)

Behaviour: entropy committed 3.70 vs masked 5.47; nearest same-step neighbour 1: 0.04, 2: 0.02, 3-4: 0.05, 5-8: 0.10, 9-16: 0.28, 17+: 0.50
own_predicted_cost_share_by_distance: 1 0.38, 2 0.09, 3-4 0.06, 5-8 0.03, 9-16 0.03, 17-32 0.04, 33-64 0.05, 65+ 0.31
probe_predicted_cost_share_by_distance: 1 0.38, 2 0.09, 3-4 0.06, 5-8 0.03, 9-16 0.03, 17-32 0.04, 33-64 0.05, 65+ 0.31
