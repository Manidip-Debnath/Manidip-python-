# Label-efficient learning on ogbn-products: active and semi-supervised label selection

> **DRAFT generated from your result files.** Every number is read from the CSV files in `results/ogbn-products/`. Check each sentence, add your own interpretation in the sections marked *(write)*, and write the final text yourself before submitting.

## 1. Introduction *(write)*

Labels are expensive and real graphs are large. We ask how far a small label budget goes on a large graph and how best to spend it:

1. **RQ1.** How does test accuracy grow with the number of labeled nodes?
2. **RQ2.** Does active selection beat random selection, and do graph-aware or diversity-aware strategies beat plain uncertainty sampling?
3. **RQ3.** Does semi-supervised learning (pseudo-labels) add more than active learning, and do the two combine?
4. **RQ4.** Are GNN explanations faithful and stable, and do they depend on how the labels were chosen?

## 2. Related work *(write)*

One or two sentences each, with citations: GNNs on large graphs [1-4]; active learning by uncertainty, coverage and diversity [5, 6]; pseudo-labeling [7]; explaining GNN predictions [8].

## 3. Dataset, profile and setup

| Property | Value |
|---|---|
| Nodes (products) | 2,449,029 |
| Edges (co-purchases) | 61,859,140 (loaders store both directions) |
| Classes (top-level categories) | 47 |
| Node features | 100 (bag-of-words reduced with PCA) |
| Split | by sales rank: top 8% train, next 2% validation, rest 90% test |
| Metric | accuracy |

Source: [OGB node property prediction](https://ogb.stanford.edu/docs/nodeprop/#ogbn-products). The split is by sales rank, so the test set (long-tail products) differs in distribution from the training set (best sellers).

Measured profile: 2,449,029 nodes, 47 classes, label pool 196,615 (8.0% of nodes), test 2,213,091. Edge homophily 0.81. Class-prior shift between pool and test (total variation) 0.165; a linear classifier separates pool nodes from test nodes with AUC 0.78 (0.5 means indistinguishable, 1.0 means fully separable), so the pool is not representative of the test set by features. Median degree is 113 in the pool and 21 in the test set. **5 classes never occur in the label pool, so no method can exceed 98.4% test accuracy.**

![Dataset profile](figures/profile.png)

Label budgets: 500, 2000, 5000, 20000 labeled nodes (up to 10.2% of the label pool). Strategies: margin, random, shift_margin. Semi-supervised modes: none, pseudo. Seeds: 3.

Baselines trained on all pool labels (Gate 1):

| model | n_train | test_acc | published_test_acc | gap_to_published | gate1 | test_macro_f1 | fit_seconds |
|---|---|---|---|---|---|---|---|
| mlp | 196615 | 0.613 | 0.611 | 0.002 | PASS | 0.230 | 7.900 |
| sign | 196615 | 0.745 | 0.805 | -0.060 | FAIL | 0.346 | 4.200 |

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
| label count equals budget (oracle audit) | PASS | 72 rows |
| all strategies identical at the first budget (ssl=none) | PASS | max spread over strategies 0.00e+00 (non-zero means pairing or determinism is broken) |
| all strategies identical at the first budget (ssl=pseudo) | PASS | max spread over strategies 0.00e+00 (non-zero means pairing or determinism is broken) |
| same number of seeds in every cell | PASS | seeds per cell: [3] |
| no duplicate rows | PASS |  |
| one training configuration per strategy | PASS | configs per strategy: margin=1, random=1, shift_margin=1 |
| accuracy within [0, 1] | PASS |  |
| largest budget leaves selection freedom (<= 30% of pool) | PASS | largest budget is 10% of the label pool; above ~30% strategies converge by construction |

## 6. Results

### 6.1 RQ1: accuracy versus label budget

With random selection, test accuracy rises from 53.9% at 500 labels to 69.4% at 20000 labels (mean over 3 seeds). 70% of that gain is already reached at 5000 labels.

![Learning curves](figures/learning_curves.png)

### 6.2 RQ2: active selection versus random

**Primary comparison** (`margin:aulc`; declared **before** any results existed): +2.06 points versus random (95% CI +1.69 to +2.43; d = 13.75; t-test p = 0.002, exact permutation p = 0.250; 3 seeds): significant. Because it was named in advance, this one test needs no multiple-comparison correction; everything else below is exploratory.

Area under the learning curve on a log-label axis (higher is better), the labels needed to match random's accuracy at the reference budget (second largest), and the label-savings factor (reference budget divided by labels needed; above 1 beats random):

| run | aulc_log_mean | aulc_log_std | labels_to_match_random_at_ref | savings_factor_at_ref |
|---|---|---|---|---|
| margin+ssl | 0.6508 | 0.0030 | 2729 | 1.8322 |
| margin | 0.6451 | 0.0016 | 2972 | 1.6826 |
| random+ssl | 0.6302 | 0.0040 | 4459 | 1.1214 |
| shift_margin+ssl | 0.6251 | 0.0053 | 4409 | 1.1341 |
| random | 0.6245 | 0.0031 | 5000 | 1.0000 |
| shift_margin | 0.6225 | 0.0044 | 4657 | 1.0737 |

Accuracy difference to random at the largest budget (20000 labels), paired by seed, with 95% confidence interval, effect size and the Holm-corrected p-value:

- **margin**: +3.56 points (95% CI +2.07 to +5.04; d = 5.95; raw t-test p = 0.009, Holm p = 0.024, 3 seeds): significant after Holm correction.
- **shift_margin**: +3.41 points (95% CI +2.98 to +3.83; d = 19.71; raw t-test p = <0.001, Holm p = 0.004, 3 seeds): significant after Holm correction.

With 3 seeds the smallest p-value an exact rank or permutation test can give is 0.2500, so those tests cannot reach 0.05 and the t-test is the only usable one; use more seeds for a firm conclusion.

**Statistical power.** With 3 seeds and 5 comparisons, a paired t-test at 80% power and Bonferroni-corrected alpha can only detect true gains of about 1.9 points (median over strategies; 1.4 points without correction). Detecting a 1-point gain would need about 6 seeds. A non-significant result below that size is therefore not evidence that a strategy does nothing.

| run | n_seeds | sd_of_paired_gap | min_detectable_pts_bonferroni | seeds_for_1pt_bonferroni | seeds_for_half_pt_bonferroni |
|---|---|---|---|---|---|
| margin | 3 | 0.006 | 2.589 | 8 | 21 |
| margin+ssl | 3 | 0.007 | 2.971 | 9 | 26 |
| random+ssl | 3 | 0.004 | 1.885 | 6 | 13 |
| shift_margin | 3 | 0.002 | 0.748 | 4 | 5 |
| shift_margin+ssl | 3 | 0.004 | 1.776 | 6 | 12 |

Mean rank across all 12 (seed, budget) blocks, 1 = best (Friedman test across strategies: p = 0.003):

| run | mean_rank |
|---|---|
| margin | 1.33 |
| shift_margin | 2.17 |
| random | 2.50 |

![Gain over random](figures/gap_to_random.png)

### 6.3 What each strategy bought

Properties of the labeled set at 20000 labels (true labels are used here for diagnosis only). Redundancy ratio is labeled neighbours per node relative to a random set of the same size; spread ratio is feature-space spread relative to random (below 1 means more redundant).

| strategy | classes_with_5plus | class_entropy_norm | js_to_test_prior | redundancy_ratio | degree_percentile | spread_ratio |
|---|---|---|---|---|---|---|
| margin | 30.333 | 0.744 | 0.118 | 1.540 | 0.433 | 0.874 |
| random | 29.000 | 0.652 | 0.061 | 1.016 | 0.501 | 0.980 |
| shift_margin | 30.667 | 0.756 | 0.106 | 1.268 | 0.362 | 0.957 |

![Bought-set diagnostics](figures/setdiag.png)

### 6.4 RQ3: semi-supervised learning and its combination with active learning

| condition | 2000 labels | 5000 labels |
|---|---|---|
| neither | 0.6105 | 0.6481 |
| SSL only | 0.6155 | 0.6528 |
| AL only (margin) | 0.6258 | 0.6775 |
| both (margin + SSL) | 0.6290 | 0.6854 |

- At 2000 labels the best condition is **both (margin + SSL)** (62.9%).
- At 5000 labels the best condition is **both (margin + SSL)** (68.5%).

![Ablation](figures/ablation.png)

**Correct & Smooth.** Gain from the post-processing step, and the gain of each strategy over random before and after it. A negative interaction means active learning and C&S fix partly the same errors:

| strategy | n_labeled | acc | acc_cs | cs_gain_pts | cs_gain_lo | cs_gain_hi | gap_to_random_raw_pts | gap_to_random_cs_pts | interaction_pts |
|---|---|---|---|---|---|---|---|---|---|
| margin | 500 | 0.54 | 0.59 | 4.62 | 3.57 | 5.66 | 0.00 | 0.00 | 0.00 |
| margin | 2000 | 0.63 | 0.68 | 4.95 | 4.00 | 5.90 | 1.53 | 1.70 | 0.17 |
| margin | 5000 | 0.68 | 0.72 | 4.51 | 3.99 | 5.03 | 2.94 | 3.21 | 0.27 |
| margin | 20000 | 0.73 | 0.78 | 5.37 | 4.31 | 6.42 | 3.56 | 4.61 | 1.05 |
| random | 500 | 0.54 | 0.59 | 4.62 | 3.57 | 5.66 | 0.00 | 0.00 | 0.00 |
| random | 2000 | 0.61 | 0.66 | 4.78 | 4.05 | 5.52 | 0.00 | 0.00 | 0.00 |
| random | 5000 | 0.65 | 0.69 | 4.24 | 3.80 | 4.68 | 0.00 | 0.00 | 0.00 |
| random | 20000 | 0.69 | 0.74 | 4.32 | 3.93 | 4.70 | 0.00 | 0.00 | 0.00 |
| shift_margin | 500 | 0.54 | 0.59 | 4.62 | 3.57 | 5.66 | 0.00 | 0.00 | 0.00 |
| shift_margin | 2000 | 0.58 | 0.64 | 6.29 | 5.44 | 7.13 | -3.28 | -1.78 | 1.51 |
| shift_margin | 5000 | 0.65 | 0.70 | 4.87 | 4.02 | 5.72 | 0.59 | 1.23 | 0.63 |
| shift_margin | 20000 | 0.73 | 0.78 | 4.97 | 4.13 | 5.82 | 3.41 | 4.06 | 0.66 |

At 20000 labels C&S adds +4.32 points to random selection; the mean interaction over strategies is +0.86 points.

![Correct & Smooth](figures/cs.png)

### 6.5 Per-class accuracy and node degree

### 6.6 RQ4: faithfulness and stability of explanations

*(Run the explainability step.)*

### 6.7 Learning-curve fits

*(Run the curve-fit step.)*

### 6.8 Robustness

*(Run the robustness step.)*

### 6.9 Cost

| strategy | ssl | train seconds per run | selection seconds per run |
|---|---|---|---|
| random | none | 2.6 | 0.0 |
| random | pseudo | 6.9 | 0.0 |
| shift_margin | none | 3.4 | 0.3 |
| shift_margin | pseudo | 10.2 | 0.3 |
| margin | pseudo | 11.1 | 0.3 |
| margin | none | 3.9 | 0.3 |

![Cost](figures/cost.png)

## 7. Analysis *(write)*

Explain why methods win or lose: class imbalance, node degree, the sales-rank distribution shift, redundancy in uncertainty sampling, calibration and pseudo-label precision, the cost-versus-gain trade-off. Tie each claim to a figure or table above.

## 8. Limitations

- One main dataset and one domain, so conclusions may not transfer to other graphs.
- Coarse top-level labels; some classes are inherently ambiguous.
- The sales-rank split mixes "few labels" with distribution shift, so a gap cannot be blamed on one cause alone.
- A single model family for the main grid and 3 seeds; small differences are within seed noise, and exact rank tests need at least 6 seeds to reach 0.05.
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