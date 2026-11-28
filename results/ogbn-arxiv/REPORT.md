# Label-efficient learning on ogbn-arxiv: active and semi-supervised label selection

> **DRAFT generated from your result files.** Every number is read from the CSV files in `results/ogbn-arxiv/`. Check each sentence, add your own interpretation in the sections marked *(write)*, and write the final text yourself before submitting.

## 1. Introduction *(write)*

Labels are expensive and real graphs are large. We ask how far a small label budget goes on a large graph and how best to spend it:

1. **RQ1.** How does test accuracy grow with the number of labeled nodes?
2. **RQ2.** Does active selection beat random selection, and do graph-aware or diversity-aware strategies beat plain uncertainty sampling?
3. **RQ3.** Does semi-supervised learning (pseudo-labels) add more than active learning, and do the two combine?
4. **RQ4.** Are GNN explanations faithful and stable, and do they depend on how the labels were chosen?

## 2. Related work *(write)*

One or two sentences each, with citations: GNNs on large graphs [1-4]; active learning by uncertainty, coverage and diversity [5, 6]; pseudo-labeling [7]; explaining GNN predictions [8].

## 3. Dataset, profile and setup

Dataset: `ogbn-arxiv`.

Measured profile: 169,343 nodes, 40 classes, label pool 90,941 (53.7% of nodes), test 48,603. Edge homophily 0.65. Class-prior shift between pool and test (total variation) 0.347; a linear classifier separates pool nodes from test nodes with AUC 0.80 (0.5 means indistinguishable, 1.0 means fully separable), so the pool is not representative of the test set by features. Median degree is 5 in the pool and 9 in the test set. Every test class occurs in the label pool.

![Dataset profile](figures/profile.png)

Label budgets: 455, 909, 1819, 4547, 9094 labeled nodes (up to 10.0% of the label pool). Strategies: age, badge, balanced_entropy, bald, coreset, degree, entropy, margin, random, shift_margin, typiclust. Semi-supervised modes: none, pseudo. Seeds: 6.

Baselines trained on all pool labels (Gate 1):

| model | n_train | test_acc | published_test_acc | gap_to_published | gate1 | test_macro_f1 | fit_seconds |
|---|---|---|---|---|---|---|---|
| mlp | 90941 | 0.559 | 0.555 | 0.004 | PASS | 0.338 | 5.400 |
| sign | 90941 | 0.702 |  |  | no reference | 0.499 | 6.400 |
| sage | 90941 | 0.692 | 0.715 | -0.023 | FAIL | 0.490 | 196.600 |

## 4. Methods

- **Model.** A SIGN-style network: an MLP on the concatenation of node features and their 1- and 2-hop propagated averages, trained from scratch at every round with a fixed recipe. A 2-layer GraphSAGE with neighbour sampling serves as a second model.
- **Selection.** Random; entropy and margin (model uncertainty); degree and PageRank (structure only); core-set (k-center greedy on embeddings); BADGE (k-means++ on gradient embeddings). Beyond the proposal: *balanced entropy* (round robin over predicted classes), *cluster-margin* (uncertain nodes spread over embedding clusters) *AGE* (entropy, density and PageRank with time-varying weights), *BALD* (mutual information from MC-dropout, which separates overlapping classes from model disagreement), *TypiClust* (the most typical node of each under-labeled cluster, model-free, for tiny budgets), *switch* (TypiClust until a set number of labels per class, then margin) and *shift-margin* (margin weighted by how much a node resembles the test distribution, from a features-only pool-vs-test classifier). Core-set, BADGE, cluster-margin, AGE and TypiClust choose from a candidate subset for speed.
- **Semi-supervised learning.** Pseudo-labels are capped per class at a multiple of that class's real label count. The default *balanced* mode fills each class's cap with its own most confident predictions; the *threshold* mode keeps only predictions above a global confidence threshold. Pseudo-labels come from the label pool, or (transductive variant) from every unlabeled node. The model is retrained on real plus pseudo labels. Random selection buys the same nodes with and without pseudo-labels, so the effect of semi-supervision is measured on paired sets.
- **Correct & Smooth.** A training-free post-processing step that spreads the model's errors on labeled nodes over the graph and then smooths the corrected predictions, using only the bought labels; both propagation strengths are fixed at 0.8, not tuned.
- **Explanations.** A 2-layer GCN trained on sampled neighbourhoods of the bought labels is explained with GNNExplainer (edge mask only), saliency and integrated gradients over edge weights. Each node's neighbourhood is sampled once with a fixed seed. Four references are evaluated with the same metrics: random edges, the edges touching the node (1-hop), and a deterministic leave-one-edge-out occlusion ranking. Two stability controls separate explainer noise from model change: the same model explained twice, and an untrained model.

## 5. Protocol and integrity checks

- Labels come only from a label oracle that refuses nodes outside the pool and repeat purchases; every result checks that purchased labels equal the budget.
- Every strategy starts from the same random labeled set within a seed. Training seeds depend only on the seed and label count, so runs are paired.
- No validation labels are used for tuning or early stopping, so validation never adds to the budget. The test set is used only for reporting.
- Results are only resumed when the training configuration hash matches, so edited settings never mix with old rows silently.

| check | status | detail |
|---|---|---|
| label count equals budget (oracle audit) | PASS | 630 rows |
| all strategies identical at the first budget (ssl=none) | PASS | max spread over strategies 0.00e+00 (non-zero means pairing or determinism is broken) |
| all strategies identical at the first budget (ssl=pseudo) | PASS | max spread over strategies 0.00e+00 (non-zero means pairing or determinism is broken) |
| same number of seeds in every cell | PASS | seeds per cell: [6] |
| no duplicate rows | PASS |  |
| one training configuration per strategy | PASS | configs per strategy: age=1, badge=1, balanced_entropy=1, bald=1, coreset=1, degree=1, entropy=1, margin=1, random=1, shift_margin=1, typiclust=1 |
| accuracy within [0, 1] | PASS |  |
| largest budget leaves selection freedom (<= 30% of pool) | PASS | largest budget is 10% of the label pool; above ~30% strategies converge by construction |

## 6. Results

### 6.1 RQ1: accuracy versus label budget

With random selection, test accuracy rises from 52.8% at 455 labels to 64.8% at 9094 labels (mean over 6 seeds). 50% of that gain is already reached at 1819 labels.

![Learning curves](figures/learning_curves.png)

### 6.2 RQ2: active selection versus random

**Primary comparison** (`margin:aulc`; declared **before** any results existed): +1.42 points versus random (95% CI +0.95 to +1.90; d = 3.14; t-test p = <0.001, exact permutation p = 0.031; 6 seeds): significant. Because it was named in advance, this one test needs no multiple-comparison correction; everything else below is exploratory.

The comparison had been looked at before this analysis (1 earlier look(s), recorded in the declaration file). Adjusted for 2 looks (Bonferroni): t-test p = 0.001, exact permutation p = 0.062.

Area under the learning curve on a log-label axis (higher is better), the labels needed to match random's accuracy at the reference budget (second largest), and the label-savings factor (reference budget divided by labels needed; above 1 beats random):

| run | aulc_log_mean | aulc_log_std | labels_to_match_random_at_ref | savings_factor_at_ref |
|---|---|---|---|---|
| shift_margin+ssl | 0.6095 | 0.0066 | 2263 | 2.0097 |
| shift_margin | 0.6075 | 0.0062 | 2341 | 1.9423 |
| margin+ssl | 0.6070 | 0.0112 | 2472 | 1.8394 |
| margin | 0.6057 | 0.0071 | 2590 | 1.7557 |
| badge | 0.6029 | 0.0062 | 2803 | 1.6222 |
| balanced_entropy+ssl | 0.6018 | 0.0107 | 2823 | 1.6105 |
| bald | 0.6011 | 0.0066 | 2844 | 1.5986 |
| entropy+ssl | 0.6009 | 0.0095 | 2847 | 1.5972 |
| balanced_entropy | 0.5999 | 0.0098 | 3011 | 1.5101 |
| entropy | 0.5985 | 0.0108 | 3128 | 1.4536 |
| bald+ssl | 0.5980 | 0.0105 | 3020 | 1.5056 |
| random+ssl | 0.5936 | 0.0045 | 3951 | 1.1508 |
| coreset+ssl | 0.5920 | 0.0105 | 3618 | 1.2569 |
| random | 0.5915 | 0.0057 | 4547 | 1.0000 |
| typiclust+ssl | 0.5893 | 0.0094 | 4327 | 1.0507 |
| coreset | 0.5891 | 0.0069 | 4065 | 1.1187 |
| typiclust | 0.5847 | 0.0069 | 4796 | 0.9481 |
| age+ssl | 0.5766 | 0.0128 | 5949 | 0.7644 |
| age | 0.5700 | 0.0118 | 6340 | 0.7171 |
| degree+ssl | 0.5541 | 0.0158 | not reached |  |
| degree | 0.5366 | 0.0180 | not reached |  |

Accuracy difference to random at the largest budget (9094 labels), paired by seed, with 95% confidence interval, effect size and the Holm-corrected p-value:

- **shift_margin**: +1.81 points (95% CI +1.21 to +2.41; d = 3.17; raw t-test p = <0.001, Holm p = 0.010, 6 seeds): significant after Holm correction.
- **badge**: +1.74 points (95% CI +1.13 to +2.35; d = 2.98; raw t-test p = <0.001, Holm p = 0.012, 6 seeds): significant after Holm correction.
- **bald**: +1.68 points (95% CI +0.96 to +2.40; d = 2.46; raw t-test p = 0.002, Holm p = 0.027, 6 seeds): significant after Holm correction.
- **margin**: +1.61 points (95% CI +1.23 to +1.99; d = 4.42; raw t-test p = <0.001, Holm p = 0.002, 6 seeds): significant after Holm correction.
- **balanced_entropy**: +1.57 points (95% CI +0.60 to +2.54; d = 1.70; raw t-test p = 0.009, Holm p = 0.098, 6 seeds): not significant after Holm correction.
- **entropy**: +0.77 points (95% CI -0.09 to +1.64; d = 0.94; raw t-test p = 0.070, Holm p = 0.561, 6 seeds): not significant after Holm correction.
- **coreset**: +0.58 points (95% CI -0.10 to +1.26; d = 0.89; raw t-test p = 0.082, Holm p = 0.572, 6 seeds): not significant after Holm correction.
- **typiclust**: -0.07 points (95% CI -0.61 to +0.46; d = -0.14; raw t-test p = 0.739, Holm p = 0.739, 6 seeds): not significant after Holm correction.
- **age**: -0.75 points (95% CI -1.72 to +0.21; d = -0.82; raw t-test p = 0.102, Holm p = 0.611, 6 seeds): not significant after Holm correction.
- **degree**: -4.34 points (95% CI -5.30 to -3.38; d = -4.73; raw t-test p = <0.001, Holm p = 0.002, 6 seeds): significant after Holm correction.

With 6 seeds the smallest p-value an exact rank or permutation test can give is 0.0312.

**Statistical power.** With 6 seeds and 20 comparisons, a paired t-test at 80% power and Bonferroni-corrected alpha can only detect true gains of about 1.9 points (median over strategies; 1.0 points without correction). Detecting a 1-point gain would need about 12 seeds. A non-significant result below that size is therefore not evidence that a strategy does nothing.

| run | n_seeds | sd_of_paired_gap | min_detectable_pts_bonferroni | seeds_for_1pt_bonferroni | seeds_for_half_pt_bonferroni |
|---|---|---|---|---|---|
| age | 6 | 0.009 | 2.552 | 18 | 56 |
| age+ssl | 6 | 0.006 | 1.732 | 11 | 28 |
| badge | 6 | 0.006 | 1.612 | 10 | 25 |
| balanced_entropy | 6 | 0.009 | 2.558 | 18 | 56 |
| balanced_entropy+ssl | 6 | 0.008 | 2.140 | 14 | 41 |
| bald | 6 | 0.007 | 1.899 | 12 | 33 |
| bald+ssl | 6 | 0.008 | 2.246 | 15 | 44 |
| coreset | 6 | 0.006 | 1.798 | 11 | 30 |
| coreset+ssl | 6 | 0.009 | 2.365 | 16 | 49 |
| degree | 6 | 0.009 | 2.540 | 18 | 55 |
| degree+ssl | 6 | 0.009 | 2.415 | 16 | 51 |
| entropy | 6 | 0.008 | 2.282 | 15 | 46 |
| entropy+ssl | 6 | 0.004 | 1.076 | 7 | 14 |
| margin | 6 | 0.004 | 1.007 | 7 | 13 |
| margin+ssl | 6 | 0.008 | 2.202 | 14 | 43 |
| random+ssl | 6 | 0.005 | 1.291 | 8 | 18 |
| shift_margin | 6 | 0.006 | 1.580 | 10 | 25 |
| shift_margin+ssl | 6 | 0.007 | 1.979 | 13 | 36 |
| typiclust | 6 | 0.005 | 1.404 | 9 | 20 |
| typiclust+ssl | 6 | 0.006 | 1.664 | 10 | 27 |

Mean rank across all 30 (seed, budget) blocks, 1 = best (Friedman test across strategies: p = <0.001):

| run | mean_rank |
|---|---|
| shift_margin | 2.80 |
| margin | 3.53 |
| badge | 4.17 |
| balanced_entropy | 4.67 |
| bald | 4.70 |
| entropy | 5.53 |
| random | 6.83 |
| coreset | 7.10 |
| typiclust | 7.80 |
| age | 8.87 |
| degree | 10.00 |

![Gain over random](figures/gap_to_random.png)

### 6.3 What each strategy bought

Properties of the labeled set at 9094 labels (true labels are used here for diagnosis only). Redundancy ratio is labeled neighbours per node relative to a random set of the same size; spread ratio is feature-space spread relative to random (below 1 means more redundant).

| strategy | classes_with_5plus | class_entropy_norm | js_to_test_prior | redundancy_ratio | degree_percentile | spread_ratio |
|---|---|---|---|---|---|---|
| age | 39.000 | 0.815 | 0.104 | 4.099 | 0.762 | 0.918 |
| balanced_entropy | 40.000 | 0.950 | 0.187 | 0.948 | 0.339 | 0.946 |
| bald | 39.000 | 0.916 | 0.147 | 1.068 | 0.351 | 1.168 |
| coreset | 39.000 | 0.870 | 0.113 | 1.422 | 0.392 | 1.249 |
| degree | 35.333 | 0.625 | 0.077 | 24.893 | 0.930 | 1.010 |
| entropy | 40.000 | 0.925 | 0.178 | 0.702 | 0.335 | 0.938 |
| margin | 39.333 | 0.905 | 0.139 | 0.719 | 0.417 | 0.981 |
| random | 38.667 | 0.832 | 0.102 | 0.984 | 0.502 | 0.994 |
| shift_margin | 39.000 | 0.842 | 0.043 | 0.505 | 0.474 | 1.013 |

![Bought-set diagnostics](figures/setdiag.png)

**Do the labels transfer to other models?** The labels were chosen with the model named in `chosen_with`; here other models are trained on exactly those labels. Gain over random in accuracy points with a 95% interval over seeds. A gain only for the selecting model means the strategy is fitting that model, not finding generally useful nodes:

| strategy | evaluated_with | chosen_with | mean_gap_pts | ci_lo | ci_hi | n_seeds |
|---|---|---|---|---|---|---|
| entropy | mlp | sign | -3.12 | -4.78 | -1.45 | 3 |
| entropy | sage | sign | 0.11 | -1.37 | 1.59 | 3 |
| entropy | sign | sign | 1.27 | 0.32 | 2.22 | 3 |
| margin | mlp | sign | -1.25 | -3.97 | 1.46 | 3 |
| margin | sage | sign | 1.13 | 0.20 | 2.06 | 3 |
| margin | sign | sign | 1.57 | 0.69 | 2.45 | 3 |
| shift_margin | mlp | sign | 1.22 | 0.15 | 2.30 | 3 |
| shift_margin | sage | sign | 1.02 | 0.40 | 1.64 | 3 |
| shift_margin | sign | sign | 2.18 | 0.80 | 3.56 | 3 |

![Label transfer](figures/transfer.png)

### 6.4 RQ3: semi-supervised learning and its combination with active learning

| condition | 909 labels | 4547 labels |
|---|---|---|
| neither | 0.5658 | 0.6198 |
| SSL only | 0.5642 | 0.6253 |
| AL only (shift_margin) | 0.5710 | 0.6450 |
| both (shift_margin + SSL) | 0.5756 | 0.6468 |

- At 909 labels the best condition is **both (shift_margin + SSL)** (57.6%).
- At 4547 labels the best condition is **both (shift_margin + SSL)** (64.7%).

![Ablation](figures/ablation.png)

Calibration (expected calibration error, lower is better) of the model trained on each strategy's labels. Pseudo-label quality depends on calibration, so a strategy that changes calibration changes how well semi-supervision works:

| strategy | n | test_acc | mean_confidence | ece |
|---|---|---|---|---|
| random | 4547 | 0.6193 | 0.8623 | 0.2431 |
| entropy | 4547 | 0.6444 | 0.8937 | 0.2493 |
| margin | 4547 | 0.6492 | 0.8819 | 0.2328 |

Across the pseudo-label grid (threshold x per-class cap) the best setting was random, threshold 0.95, cap 4x: +1.42 points (pseudo-label precision 84.9%); the worst was entropy, threshold 0.8, cap 4x: -0.78 points.

![Pseudo-label analysis](figures/ssl_analysis.png)

**Correct & Smooth.** Gain from the post-processing step, and the gain of each strategy over random before and after it. A negative interaction means active learning and C&S fix partly the same errors:

| strategy | n_labeled | acc | acc_cs | cs_gain_pts | cs_gain_lo | cs_gain_hi | gap_to_random_raw_pts | gap_to_random_cs_pts | interaction_pts |
|---|---|---|---|---|---|---|---|---|---|
| age | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| age | 909 | 0.54 | 0.57 | 3.49 | 3.03 | 3.94 | -2.90 | -3.59 | -0.69 |
| age | 1819 | 0.56 | 0.59 | 3.44 | 3.13 | 3.76 | -3.27 | -3.80 | -0.52 |
| age | 4547 | 0.60 | 0.63 | 3.21 | 2.82 | 3.60 | -1.91 | -2.16 | -0.25 |
| age | 9094 | 0.64 | 0.67 | 2.90 | 2.56 | 3.23 | -0.75 | -1.34 | -0.58 |
| badge | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| badge | 909 | 0.57 | 0.60 | 3.65 | 3.08 | 4.22 | 0.14 | -0.38 | -0.52 |
| badge | 1819 | 0.60 | 0.64 | 3.56 | 3.11 | 4.01 | 1.62 | 1.21 | -0.41 |
| badge | 4547 | 0.64 | 0.67 | 3.09 | 2.81 | 3.37 | 1.76 | 1.39 | -0.37 |
| badge | 9094 | 0.67 | 0.70 | 2.98 | 2.52 | 3.45 | 1.74 | 1.24 | -0.50 |
| balanced_entropy | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| balanced_entropy | 909 | 0.56 | 0.60 | 3.82 | 3.17 | 4.46 | -0.46 | -0.82 | -0.36 |
| balanced_entropy | 1819 | 0.60 | 0.64 | 3.31 | 2.95 | 3.67 | 1.41 | 0.76 | -0.66 |
| balanced_entropy | 4547 | 0.63 | 0.66 | 2.98 | 2.69 | 3.27 | 1.45 | 0.97 | -0.48 |
| balanced_entropy | 9094 | 0.66 | 0.69 | 2.98 | 2.68 | 3.27 | 1.57 | 1.06 | -0.51 |
| bald | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| bald | 909 | 0.56 | 0.60 | 4.16 | 3.45 | 4.87 | -0.53 | -0.54 | -0.02 |
| bald | 1819 | 0.60 | 0.63 | 3.56 | 2.86 | 4.26 | 1.06 | 0.66 | -0.40 |
| bald | 4547 | 0.64 | 0.67 | 2.91 | 2.66 | 3.16 | 2.23 | 1.69 | -0.55 |
| bald | 9094 | 0.66 | 0.69 | 2.84 | 2.42 | 3.25 | 1.68 | 1.04 | -0.65 |
| coreset | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| coreset | 909 | 0.55 | 0.59 | 4.45 | 3.74 | 5.16 | -1.61 | -1.34 | 0.28 |
| coreset | 1819 | 0.59 | 0.63 | 4.06 | 3.38 | 4.75 | -0.20 | -0.11 | 0.10 |
| coreset | 4547 | 0.62 | 0.66 | 3.40 | 3.06 | 3.73 | 0.47 | 0.41 | -0.06 |
| coreset | 9094 | 0.65 | 0.69 | 3.40 | 3.04 | 3.76 | 0.58 | 0.50 | -0.08 |
| degree | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| degree | 909 | 0.52 | 0.56 | 4.83 | 4.07 | 5.58 | -4.99 | -4.33 | 0.65 |
| degree | 1819 | 0.52 | 0.56 | 4.54 | 3.73 | 5.36 | -7.12 | -6.54 | 0.58 |
| degree | 4547 | 0.55 | 0.59 | 3.78 | 3.28 | 4.28 | -7.16 | -6.84 | 0.32 |
| degree | 9094 | 0.60 | 0.64 | 3.22 | 3.02 | 3.43 | -4.34 | -4.60 | -0.26 |
| entropy | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| entropy | 909 | 0.56 | 0.60 | 3.78 | 3.32 | 4.24 | -0.35 | -0.74 | -0.39 |
| entropy | 1819 | 0.60 | 0.63 | 3.45 | 3.07 | 3.82 | 1.24 | 0.72 | -0.52 |
| entropy | 4547 | 0.63 | 0.66 | 3.02 | 2.90 | 3.13 | 1.34 | 0.90 | -0.44 |
| entropy | 9094 | 0.66 | 0.69 | 3.10 | 2.74 | 3.45 | 0.77 | 0.39 | -0.38 |
| margin | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| margin | 909 | 0.57 | 0.61 | 3.74 | 3.47 | 4.00 | 0.65 | 0.21 | -0.44 |
| margin | 1819 | 0.61 | 0.64 | 3.26 | 2.87 | 3.65 | 1.74 | 1.04 | -0.70 |
| margin | 4547 | 0.64 | 0.67 | 2.97 | 2.63 | 3.32 | 2.31 | 1.82 | -0.49 |
| margin | 9094 | 0.66 | 0.69 | 2.81 | 2.59 | 3.03 | 1.61 | 0.94 | -0.67 |
| random | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| random | 909 | 0.57 | 0.61 | 4.17 | 3.90 | 4.45 | 0.00 | 0.00 | 0.00 |
| random | 1819 | 0.59 | 0.63 | 3.97 | 3.67 | 4.26 | 0.00 | 0.00 | 0.00 |
| random | 4547 | 0.62 | 0.65 | 3.46 | 3.21 | 3.70 | 0.00 | 0.00 | 0.00 |
| random | 9094 | 0.65 | 0.68 | 3.48 | 3.28 | 3.68 | 0.00 | 0.00 | 0.00 |
| shift_margin | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| shift_margin | 909 | 0.57 | 0.61 | 3.45 | 3.06 | 3.84 | 0.52 | -0.21 | -0.73 |
| shift_margin | 1819 | 0.61 | 0.64 | 2.93 | 2.70 | 3.17 | 2.23 | 1.20 | -1.03 |
| shift_margin | 4547 | 0.64 | 0.67 | 2.69 | 2.50 | 2.87 | 2.51 | 1.74 | -0.77 |
| shift_margin | 9094 | 0.67 | 0.69 | 2.66 | 2.31 | 3.01 | 1.81 | 0.99 | -0.82 |
| typiclust | 455 | 0.53 | 0.57 | 4.14 | 3.00 | 5.29 | 0.00 | 0.00 | 0.00 |
| typiclust | 909 | 0.56 | 0.60 | 3.99 | 3.38 | 4.59 | -1.05 | -1.23 | -0.19 |
| typiclust | 1819 | 0.57 | 0.61 | 3.75 | 3.35 | 4.14 | -1.37 | -1.59 | -0.22 |
| typiclust | 4547 | 0.62 | 0.65 | 3.43 | 3.25 | 3.62 | -0.23 | -0.25 | -0.02 |
| typiclust | 9094 | 0.65 | 0.68 | 3.28 | 3.09 | 3.47 | -0.07 | -0.27 | -0.20 |

At 9094 labels C&S adds +3.48 points to random selection; the mean interaction over strategies is -0.47 points.

![Correct & Smooth](figures/cs.png)

**Shift study** (run on `ogbn-arxiv`). Gain from pseudo-labels over no pseudo-labels, per setting (scope = where pseudo-labels come from; mode = threshold or class-balanced), at 4547 labels:

| strategy | setting | acc | gain_over_no_pseudo_pts | gain_lo | gain_hi | n_seeds |
|---|---|---|---|---|---|---|
| margin | pool + threshold | 0.64 | 0.21 | -2.03 | 2.45 | 3 |
| margin | pool + balanced | 0.64 | 0.29 | -1.99 | 2.57 | 3 |
| margin | all + threshold | 0.65 | 1.01 | -1.85 | 3.88 | 3 |
| margin | all + balanced | 0.64 | 0.55 | -2.78 | 3.88 | 3 |
| random | pool + threshold | 0.63 | 0.80 | -0.63 | 2.23 | 3 |
| random | pool + balanced | 0.63 | 0.31 | -0.35 | 0.97 | 3 |
| random | all + threshold | 0.62 | 0.16 | -1.09 | 1.40 | 3 |
| random | all + balanced | 0.63 | 0.28 | -0.07 | 0.63 | 3 |
| shift_margin | pool + threshold | 0.65 | 0.61 | -0.11 | 1.34 | 3 |
| shift_margin | pool + balanced | 0.65 | 0.59 | -1.15 | 2.32 | 3 |
| shift_margin | all + threshold | 0.65 | 0.66 | -0.33 | 1.65 | 3 |
| shift_margin | all + balanced | 0.65 | 0.62 | -0.34 | 1.59 | 3 |

![Shift study](figures/shift_study.png)

### 6.5 Per-class accuracy and node degree

![Per-class accuracy](figures/per_class.png)

![Accuracy by degree](figures/by_degree.png)

*(Write: which classes and which node-degree groups benefit or lose, and why.)*

### 6.6 RQ4: faithfulness and stability of explanations

Fidelity of the top-k edges of GNNExplainer against references. *flip* is the share of predictions that change when the edges are removed (necessity); *keep* is the share that survive when only those edges remain (sufficiency). *rand* removes or keeps random edges, *hop1* the edges touching the node, *occ* a leave-one-edge-out ranking:

| strategy | budget | gcn_acc | flip_top | flip_rand | flip_hop1 | flip_occ | keep_top | keep_rand | keep_hop1 | keep_occ | drop_wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| entropy | 909 | 0.348 | 0.246 | 0.187 | 0.463 | 0.751 | 0.447 | 0.410 | 0.572 | 0.850 | 0.011 |
| entropy | 9094 | 0.463 | 0.179 | 0.165 | 0.460 | 0.727 | 0.428 | 0.457 | 0.650 | 0.901 | 0.604 |
| margin | 909 | 0.385 | 0.225 | 0.181 | 0.481 | 0.778 | 0.433 | 0.435 | 0.628 | 0.850 | 0.014 |
| margin | 9094 | 0.468 | 0.193 | 0.175 | 0.463 | 0.695 | 0.463 | 0.479 | 0.639 | 0.909 | 0.042 |
| random | 909 | 0.366 | 0.259 | 0.186 | 0.487 | 0.765 | 0.428 | 0.409 | 0.602 | 0.813 | 0.001 |
| random | 9094 | 0.439 | 0.195 | 0.181 | 0.473 | 0.730 | 0.406 | 0.452 | 0.620 | 0.893 | 0.848 |

Averaged over conditions, removing GNNExplainer's top edges flips 21.6% of predictions, random edges 17.9%, 1-hop edges 47.1% and the occlusion ranking 74.1%. The occlusion ranking is far above random, so these metrics can detect a good ranking; GNNExplainer's top edges are more necessary than random edges.

Every explainer under both evaluation protocols: *remove* deletes edges (degrees renormalised), *mask* zeroes their messages (what GNNExplainer optimises). Averages over nodes, models and budgets:

| method | protocol | flip | keep | drop | drop_vs_random_p | necessity_rank |
|---|---|---|---|---|---|---|
| 1-hop edges | mask | 0.552 | 0.489 | 0.458 | 0.000 | 4.000 |
| 1-hop edges | remove | 0.453 | 0.609 | 0.259 | 0.000 | 4.000 |
| GNNExplainer | mask | 0.232 | 0.275 | 0.157 | 0.000 | 5.000 |
| GNNExplainer | remove | 0.216 | 0.434 | 0.080 | 0.000 | 5.000 |
| integrated gradients | mask | 0.673 | 0.635 | 0.495 | 0.000 | 3.000 |
| integrated gradients | remove | 0.675 | 0.857 | 0.437 | 0.000 | 2.000 |
| occlusion | mask | 0.772 | 0.718 | 0.530 | 0.000 | 1.000 |
| occlusion | remove | 0.741 | 0.869 | 0.456 | 0.000 | 1.000 |
| random edges | mask | 0.184 | 0.281 | 0.141 |  | 6.000 |
| random edges | remove | 0.173 | 0.432 | 0.057 |  | 6.000 |
| saliency | mask | 0.726 | 0.649 | 0.534 | 0.000 | 2.000 |
| saliency | remove | 0.667 | 0.818 | 0.428 | 0.000 | 3.000 |

The ranking of explainers is different under the two protocols; the most necessary edges come from **occlusion**. 

![Explainers under two protocols](explain/explain_methods.png)

Stability: overlap of top-ranked edge sets (Jaccard) against the overlap expected by chance, with the Spearman correlation of the full edge rankings:

| kind | jaccard | chance | spearman | times_chance |
|---|---|---|---|---|
| between label budgets | 0.138 | 0.127 | 0.067 | 1.092 |
| between training seeds | 0.150 | 0.127 | 0.132 | 1.183 |
| integrated gradients: between label budgets | 0.464 | 0.127 | 0.431 | 3.660 |
| integrated gradients: between training seeds | 0.594 | 0.127 | 0.649 | 4.685 |
| occlusion: between label budgets | 0.332 | 0.127 | 0.220 | 2.618 |
| occlusion: between training seeds | 0.457 | 0.127 | 0.456 | 3.606 |
| same model, explainer restarted | 0.187 | 0.127 | 0.374 | 1.478 |

The *same model explained twice* reaches Jaccard 0.19, the ceiling for any stability claim; models trained with different seeds reach 0.15. Instability below the ceiling comes from the model, instability up to the ceiling comes from the explainer itself.

Sanity check (untrained model): explanations of a randomly initialised model agree with those of the trained model at Jaccard 0.13 (chance 0.13), Spearman 0.00. High agreement would mean the explainer is describing the graph, not the model.

![Fidelity](explain/explain_fidelity.png)

![Stability](explain/explain_stability.png)

### 6.7 Learning-curve fits

Power-law fits (accuracy = a - b n^-c) to the mean curves with a bootstrap over seeds. With only a handful of budgets the asymptote is poorly identified (note the wide intervals); treat projections as indicative:

| run | asymptote | asymptote_lo | asymptote_hi | exponent_c | projected_acc | projected_lo | projected_hi | projected_at |
|---|---|---|---|---|---|---|---|---|
| age | 1.000 | 1.000 | 1.000 | 0.088 | 0.670 | 0.662 | 0.679 | 36376 |
| typiclust | 1.000 | 1.000 | 1.000 | 0.095 | 0.686 | 0.679 | 0.695 | 36376 |
| typiclust+ssl | 1.000 | 1.000 | 1.000 | 0.097 | 0.692 | 0.686 | 0.697 | 36376 |
| coreset | 1.000 | 0.903 | 1.000 | 0.104 | 0.698 | 0.690 | 0.705 | 36376 |
| bald+ssl | 1.000 | 1.000 | 1.000 | 0.113 | 0.712 | 0.706 | 0.717 | 36376 |
| coreset+ssl | 1.000 | 0.930 | 1.000 | 0.103 | 0.699 | 0.694 | 0.703 | 36376 |
| degree+ssl | 1.000 | 1.000 | 1.000 | 0.062 | 0.632 | 0.627 | 0.635 | 36376 |
| degree | 1.000 | 1.000 | 1.000 | 0.052 | 0.608 | 0.601 | 0.614 | 36376 |
| random+ssl | 1.000 | 0.731 | 1.000 | 0.099 | 0.696 | 0.673 | 0.702 | 36376 |
| age+ssl | 1.000 | 1.000 | 1.000 | 0.088 | 0.674 | 0.669 | 0.683 | 36376 |
| bald | 0.976 | 0.829 | 1.000 | 0.125 | 0.716 | 0.707 | 0.720 | 36376 |
| random | 0.902 | 0.727 | 1.000 | 0.124 | 0.687 | 0.670 | 0.694 | 36376 |
| balanced_entropy | 0.899 | 0.744 | 1.000 | 0.151 | 0.708 | 0.693 | 0.717 | 36376 |
| badge | 0.819 | 0.730 | 1.000 | 0.210 | 0.703 | 0.690 | 0.713 | 36376 |
| margin+ssl | 0.805 | 0.765 | 0.904 | 0.236 | 0.707 | 0.701 | 0.714 | 36376 |
| entropy | 0.789 | 0.745 | 0.981 | 0.226 | 0.692 | 0.687 | 0.697 | 36376 |
| entropy+ssl | 0.786 | 0.726 | 0.890 | 0.235 | 0.694 | 0.684 | 0.702 | 36376 |
| margin | 0.759 | 0.716 | 0.839 | 0.296 | 0.696 | 0.687 | 0.706 | 36376 |
| shift_margin | 0.750 | 0.724 | 0.789 | 0.326 | 0.697 | 0.692 | 0.701 | 36376 |
| balanced_entropy+ssl | 0.739 | 0.712 | 0.793 | 0.309 | 0.685 | 0.680 | 0.692 | 36376 |
| shift_margin+ssl | 0.732 | 0.721 | 0.750 | 0.374 | 0.692 | 0.690 | 0.696 | 36376 |

![Curve fits](figures/curvefit.png)

### 6.8 Robustness

Do conclusions survive a different network or noisy labels? Kendall tau compares the ranking of strategies with the default setting; 'same sign' is the share of strategies whose gain over random keeps its sign:

| variant | kendall_tau_vs_default | same_sign_of_gap_as_default |
|---|---|---|
| 20% label noise | 0.333 | 1.000 |
| 40% label noise | 0.333 | 1.000 |
| narrow net + strong weight decay | 1.000 | 1.000 |
| one-shot selection (one huge batch) | 1.000 | 1.000 |
| small batches | 1.000 | 1.000 |
| wide net + high dropout | 1.000 | 1.000 |

![Robustness](figures/robustness.png)

### 6.9 Cost

| strategy | ssl | train seconds per run | selection seconds per run |
|---|---|---|---|
| random | none | 11.0 | 0.0 |
| random | pseudo | 26.4 | 0.0 |
| degree | pseudo | 27.1 | 0.0 |
| degree | none | 12.1 | 0.0 |
| entropy | pseudo | 45.4 | 0.4 |
| entropy | none | 20.4 | 0.4 |
| shift_margin | pseudo | 44.9 | 0.5 |
| shift_margin | none | 20.2 | 0.5 |
| margin | none | 20.4 | 0.6 |
| margin | pseudo | 45.9 | 0.6 |
| balanced_entropy | pseudo | 45.6 | 0.6 |
| balanced_entropy | none | 20.6 | 0.6 |
| age | pseudo | 47.6 | 1.4 |
| age | none | 20.9 | 1.4 |
| badge | none | 20.4 | 5.1 |
| bald | none | 20.6 | 8.2 |
| bald | pseudo | 46.1 | 8.2 |
| coreset | none | 21.4 | 14.3 |
| coreset | pseudo | 48.5 | 14.4 |
| typiclust | pseudo | 26.2 | 76.4 |
| typiclust | none | 11.7 | 77.9 |

![Cost](figures/cost.png)

## 7. Analysis *(write)*

Explain why methods win or lose: class imbalance, node degree, the sales-rank distribution shift, redundancy in uncertainty sampling, calibration and pseudo-label precision, the cost-versus-gain trade-off. Tie each claim to a figure or table above.

## 8. Limitations

- One main dataset and one domain, so conclusions may not transfer to other graphs.
- Coarse top-level labels; some classes are inherently ambiguous.
- The sales-rank split mixes "few labels" with distribution shift, so a gap cannot be blamed on one cause alone.
- A single model family for the main grid and 6 seeds; small differences are within seed noise, and exact rank tests need at least 6 seeds to reach 0.05.
- Power is limited: the number of seeds sets the smallest gain that can be detected after correction (see 6.2); report effect sizes with intervals, not only p-values.
- Strategies are chosen with a SIGN-style model but explained with a GCN; the labels, not the explained model, are what is shared.
- GNNExplainer is a stochastic optimisation whose soft-mask objective differs from the hard edge removal used to test it; see the controls above.
- In the main grid pseudo-labels come only from the label pool; the shift study tests the transductive variant.
- Correct & Smooth uses fixed propagation strengths (no validation labels allowed), so its gain is a lower bound on a tuned version.
- The shift study in quick mode runs on a synthetic graph built to mimic the sales-rank split; it shows the mechanism, not the size of the effect on ogbn-products.
- Budgets near the pool size leave no room to choose, so every strategy converges; budgets here are capped well below it.

## 9. Conclusion *(write)*

One short paragraph per research question, using the numbers above.

## References

1. Hu et al. Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS 2020.
2. Hamilton, Ying, Leskovec. Inductive Representation Learning on Large Graphs (GraphSAGE). NeurIPS 2017.
3. Kipf, Welling. Semi-Supervised Classification with Graph Convolutional Networks. ICLR 2017.
4. Frasca et al. SIGN: Scalable Inception Graph Neural Networks. ICML 2020 Graph Representation Learning workshop.
5. Sener, Savarese. Active Learning for Convolutional Neural Networks: A Core-Set Approach. ICLR 2018.
6. Ash et al. Deep Batch Active Learning by Diverse, Uncertain Gradient Embeddings (BADGE). ICLR 2020.
7. Lee. Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks. ICML 2013 workshop.
8. Ying et al. GNNExplainer: Generating Explanations for Graph Neural Networks. NeurIPS 2019.
9. Huang et al. Combining Label Propagation and Simple Models Out-performs Graph Neural Networks (Correct & Smooth). ICLR 2021.
10. Hacohen, Dekel, Weinshall. Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets (TypiClust). ICML 2022.
11. Houlsby et al. Bayesian Active Learning for Classification and Preference Learning (BALD). 2011; Gal, Islam, Ghahramani. Deep Bayesian Active Learning with Image Data. ICML 2017.
12. Citovsky et al. Batch Active Learning at Scale (Cluster-Margin). NeurIPS 2021.
13. Cai, Zheng, Chang. Active Learning for Graph Embedding (AGE). 2017.
14. Zou et al. Unsupervised Domain Adaptation for Semantic Segmentation via Class-Balanced Self-Training. ECCV 2018.
15. Sundararajan, Taly, Yan. Axiomatic Attribution for Deep Networks (Integrated Gradients). ICML 2017.
16. Adebayo et al. Sanity Checks for Saliency Maps. NeurIPS 2018.

*These references are written from memory; check titles, venues and years before submitting.*