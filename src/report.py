"""Report draft and requirements checklist, both generated from the result files.

Everything numeric is read from results/<dataset>/ (CSV files written by the other steps);
nothing is typed in by hand except the static dataset facts for ogbn-products, which were
checked against https://ogb.stanford.edu/docs/nodeprop/ .
"""
from __future__ import annotations

import argparse
import base64
import os
import re

import numpy as np
import pandas as pd

PRODUCTS_FACTS = [("Nodes (products)", "2,449,029"), ("Edges (co-purchases)", "61,859,140 (loaders store both directions)"),
                  ("Classes (top-level categories)", "47"), ("Node features", "100 (bag-of-words reduced with PCA)"),
                  ("Split", "by sales rank: top 8% train, next 2% validation, rest 90% test"), ("Metric", "accuracy")]

REFERENCES = """\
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

*These references are written from memory; check titles, venues and years before submitting.*"""


def _read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def _md_table(df, floats=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{floats}f}" if isinstance(v, (float, np.floating)) and not pd.isna(v)
                         else ("" if (isinstance(v, float) and pd.isna(v)) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _p(v):
    return "n/a" if pd.isna(v) else (f"{v:.3f}" if v >= 0.001 else "<0.001")


# --------------------------------------------------------------------------- checklist
def check_requirements(dataset, root="results"):
    d = os.path.join(root, dataset)
    F = f"{d}/figures"
    df, base = _read(f"{d}/results.csv"), _read(f"{d}/baselines.csv")
    stats, ab, sanity = _read(f"{F}/stats.csv"), _read(f"{F}/ablation.csv"), _read(f"{F}/sanity.csv")
    ex, ex_s = _read(f"{d}/explain/explain_nodes.csv"), _read(f"{d}/explain/explain_summary.csv")
    items = []

    def add(tier, req, status, evidence):
        items.append(dict(tier=tier, requirement=req, status=status, evidence=evidence))

    if df is None:
        add("Minimum", "Main experiment run", "MISSING", f"{d}/results.csv not found")
        return pd.DataFrame(items)
    strategies = set(df.strategy)
    last = df.n_labeled.max()
    seeds_min = int(df[df.n_labeled == last].groupby(["strategy", "ssl"]).seed.nunique().min())
    n_budgets = df.n_labeled.nunique()
    exists = lambda f: os.path.exists(f"{F}/{f}")

    models = set(base.model) if base is not None else set()
    add("Minimum", "Baselines on all labels: MLP, SIGN, GraphSAGE",
        "DONE" if {"mlp", "sign", "sage"} <= models else ("PARTIAL" if models else "MISSING"),
        "ran: " + (", ".join(sorted(models)) or "none") + (" | test acc " + ", ".join(f"{r.model} {r.test_acc:.3f}" for r in base.itertuples()) if base is not None else ""))
    if base is not None and "gate1" in base:
        g1 = {m: str(v) for m, v in zip(base.model, base.gate1)}
        judged = [v for v in g1.values() if v in ("PASS", "FAIL")]
        add("Check", "Gate 1: baselines within 2 points of the published OGB accuracy",
            "FAIL" if "FAIL" in judged else ("DONE" if judged else "MANUAL"),
            ", ".join(f"{m}: {v}" for m, v in g1.items()) + " (published values are stored for ogbn-products and ogbn-arxiv)")
    add("Minimum", "Random, entropy and margin learning curves", "DONE" if {"random", "entropy", "margin"} <= strategies else "PARTIAL", "strategies: " + ", ".join(sorted(strategies)))
    add("Minimum", "5 label budgets", "DONE" if n_budgets >= 5 else "PARTIAL", f"{n_budgets} budgets")
    add("Minimum", "At least 3 seeds", "DONE" if seeds_min >= 3 else "PARTIAL", f"{seeds_min} seeds (fewest over strategies)")
    add("Target", "Core-set and a centrality heuristic", "DONE" if "coreset" in strategies and ({"degree", "pagerank"} & strategies) else "PARTIAL", "")
    add("Target", "Pseudo-labeling (semi-supervised) runs", "DONE" if "pseudo" in set(df.ssl) else "MISSING", "")
    add("Target", "Four-condition ablation (neither / SSL / AL / both)", "DONE" if ab is not None and ab.condition.nunique() == 4 else "MISSING", "ablation.csv" if ab is not None else "run the ablation step")
    add("Target", "5 seeds for the main comparison", "DONE" if seeds_min >= 5 else "PARTIAL", f"{seeds_min} of 5")
    add("Target", "Paired significance tests with multiple-comparison correction", "DONE" if stats is not None and "holm_p" in stats and stats.holm_p.notna().any() else "MISSING",
        "stats.csv: t-test, exact permutation test, Holm correction, 95% CI, effect size" if stats is not None else "run the analysis step")
    add("Target", "Tests able to reach p < 0.05 (at least 6 seeds for exact rank tests)", "DONE" if seeds_min >= 6 else "PARTIAL",
        f"{seeds_min} seeds: smallest possible two-sided exact p = {2 / 2 ** max(seeds_min, 1):.4f}")
    n_ex = int(ex.node.nunique()) if ex is not None else 0
    add("Target", "Explainer on about 200 nodes (fidelity, stability)", "DONE" if n_ex >= 180 else ("PARTIAL" if n_ex else "MISSING"),
        f"{n_ex} distinct nodes explained (200 requested; nodes with too few edges for a top-5 explanation are skipped)")
    add("Target", "Explainer controls: random-edge, 1-hop and occlusion baselines, explainer restart, untrained-model check",
        "DONE" if ex_s is not None and "flip_occ" in ex_s and os.path.exists(f"{d}/explain/explain_sanity_nodes.csv") else "MISSING", "")
    add("Target", "Cost of each strategy measured", "DONE" if df.select_time.sum() > 0 else "MISSING", "selection and training time per run")
    add("Target", "Per-class and degree analysis", "DONE" if exists("per_class.csv") and exists("by_degree.csv") else "MISSING", "")
    add("Target", "Integrity checks pass (oracle audit, pairing, seeds, selection freedom)",
        "DONE" if sanity is not None and (sanity.status == "PASS").all() else ("MISSING" if sanity is None else "FAIL"),
        "" if sanity is None else f"{int((sanity.status == 'PASS').sum())} of {len(sanity)} pass" + ("" if (sanity.status == "PASS").all() else ": " + "; ".join(sanity[sanity.status != "PASS"].check)))
    pj = os.path.join(d, "preregistration.json")
    if os.path.exists(pj):
        import json
        pr = json.load(open(pj))
        add("Target", "Primary comparison declared before the results", "DONE" if not pr["results_existed_at_declaration"] else "PARTIAL",
            f"'{pr['primary']}' declared {pr['declared_at']}" + ("" if not pr["results_existed_at_declaration"] else " (after results existed: exploratory)"))
    else:
        add("Target", "Primary comparison declared before the results", "MISSING", "run the declaration cell before the experiment")
    add("Target", "Statistical power analysis (minimum detectable gain, seeds needed)", "DONE" if exists("power.csv") else "MISSING", "")
    add("Target", "Dataset profile and distribution-shift diagnostics", "DONE" if exists("profile.csv") else "MISSING", "")
    add("Stretch", "BADGE selection", "DONE" if "badge" in strategies else "MISSING", "")
    new = {"balanced_entropy", "cluster_margin", "age"} & strategies
    add("Stretch", "Beyond the proposal: class-balanced, diversity-aware and AGE selection", "DONE" if len(new) == 3 else ("PARTIAL" if new else "MISSING"), ", ".join(sorted(new)))
    add("Stretch", "Correct & Smooth post-processing and its interaction with active learning", "DONE" if exists("cs.csv") else "MISSING", "")
    add("Stretch", "Shift study: pseudo-label scope and class-balanced pseudo-labels", "DONE" if exists("scope.csv") else "MISSING", "")
    add("Stretch", "Explainers compared under two evaluation protocols (GNNExplainer, saliency, integrated gradients, occlusion)",
        "DONE" if os.path.exists(f"{d}/explain/explain_methods_summary.csv") else "MISSING", "")
    sw = _read(f"{d}/results_switch.csv")
    budget_aware = (strategies | (set(sw.strategy) if sw is not None else set())) & {"typiclust", "switch"}
    add("Stretch", "Budget-aware selection (TypiClust and switch)",
        "DONE" if budget_aware == {"typiclust", "switch"} else ("PARTIAL" if budget_aware else "MISSING"),
        ", ".join(sorted(budget_aware)) + (" (switch in results_switch.csv)" if sw is not None and "switch" in set(sw.strategy) else ""))
    tj = os.path.join(root, "tests_summary.json")
    if os.path.exists(tj):
        import json
        ts = json.load(open(tj))
        add("Check", "Automated test suite passes", "DONE" if ts.get("failed", 1) == 0 else "FAIL", f"{ts.get('passed', 0)} passed, {ts.get('failed', 0)} failed")
    add("Stretch", "MC-dropout BALD selection", "DONE" if "bald" in strategies else "MISSING", "")
    add("Stretch", "Label transfer: do bought labels help other models?", "DONE" if exists("transfer_summary.csv") else "MISSING", "")
    add("Stretch", "What the strategies bought (class coverage, redundancy, degree bias)", "DONE" if exists("setdiag.csv") else "MISSING", "")
    add("Stretch", "Calibration and pseudo-label threshold analysis", "DONE" if exists("calibration.csv") and exists("ssl_grid.csv") else "MISSING", "")
    add("Stretch", "Robustness to hyperparameters and noisy labels", "DONE" if exists("robustness.csv") else "MISSING", "")
    add("Stretch", "Learning-curve fits with bootstrap intervals", "DONE" if exists("curvefit.csv") else "MISSING", "")
    others = sorted(x for x in os.listdir(root) if x != dataset and os.path.exists(f"{root}/{x}/results.csv")) if os.path.isdir(root) else []
    real = [x for x in others if x.startswith("ogbn-")]   # pilot or test datasets (Cora, synthetic) do not count here
    add("Stretch", "Second real dataset (OGB)", "DONE" if real else "MISSING",
        ", ".join(real) if real else ("only pilot data: " + ", ".join(others) if others else "run the other OGB dataset"))
    add("Stretch", "Active + semi-supervised combined", "DONE" if (df[(df.strategy != "random") & (df.ssl == "pseudo")].shape[0] > 0) else "MISSING", "")
    add("Stretch", "Public, reproducible repository", "MANUAL", "code, README and run_all.sh exist; publishing is up to you")
    add("Deliverable", "Reproducible code", "DONE", "this notebook and the src/ modules")
    add("Deliverable", "Report (8 to 10 pages)", "MANUAL", "draft in REPORT.md; write the analysis and proofread")
    add("Deliverable", "Final presentation", "MANUAL", "to do")
    return pd.DataFrame(items)


# --------------------------------------------------------------------------- report
def _html(md_text, base_dir):
    try:
        import markdown
    except ImportError:
        return None

    def embed(m):
        path = os.path.join(base_dir, m.group(2))
        if not os.path.exists(path):
            return m.group(0)
        return f"![{m.group(1)}](data:image/png;base64,{base64.b64encode(open(path, 'rb').read()).decode()})"

    body = markdown.markdown(re.sub(r"!\[(.*?)\]\((.*?)\)", embed, md_text), extensions=["tables"])
    return ("<html><head><meta charset='utf-8'><style>body{font-family:Georgia,serif;max-width:900px;margin:2em auto;line-height:1.5}"
            "table{border-collapse:collapse;font-size:0.85em}td,th{border:1px solid #999;padding:3px 8px}img{max-width:100%}"
            "blockquote{background:#fff7d6;margin:1em 0;padding:0.5em 1em}</style></head><body>" + body + "</body></html>")


def report_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--results_root", default="results")
    a = p.parse_args(argv)
    d = os.path.join(a.results_root, a.dataset)
    F = f"{d}/figures"
    df, summ = _read(f"{d}/results.csv"), _read(f"{F}/summary.csv")
    stats, aulc, ranks, sanity = _read(f"{F}/stats.csv"), _read(f"{F}/aulc_and_labels_needed.csv"), _read(f"{F}/ranks.csv"), _read(f"{F}/sanity.csv")
    ab, base, prof = _read(f"{F}/ablation.csv"), _read(f"{d}/baselines.csv"), _read(f"{F}/profile.csv")
    setd, cal, grid = _read(f"{F}/setdiag.csv"), _read(f"{F}/calibration.csv"), _read(f"{F}/ssl_grid.csv")
    plc, fit, rob, robs = _read(f"{F}/pl_curve.csv"), _read(f"{F}/curvefit.csv"), _read(f"{F}/robustness.csv"), _read(f"{F}/robustness_summary.csv")
    pw, trs = _read(f"{F}/power.csv"), _read(f"{F}/transfer_summary.csv")
    prim, csd, scope = _read(f"{F}/primary.csv"), _read(f"{F}/cs.csv"), _read(f"{F}/scope.csv")
    em = _read(f"{d}/explain/explain_methods_summary.csv")
    ex_s, ex_st, ex_san = _read(f"{d}/explain/explain_summary.csv"), _read(f"{d}/explain/explain_stability.csv"), _read(f"{d}/explain/explain_sanity_nodes.csv")
    if df is None or summ is None:
        raise SystemExit(f"run the main experiment and the analysis first ({d}/results.csv and figures/summary.csv are needed)")

    budgets = sorted(df.n_labeled.unique())
    seeds = df.seed.nunique()
    L = []
    w = L.append
    w(f"# Label-efficient learning on {a.dataset}: active and semi-supervised label selection\n")
    w(f"> **DRAFT generated from your result files.** Every number is read from the CSV files in `{d}/`. "
      "Check each sentence, add your own interpretation in the sections marked *(write)*, and write the final text yourself before submitting.\n")

    w("## 1. Introduction *(write)*\n")
    w("Labels are expensive and real graphs are large. We ask how far a small label budget goes on a large graph and how best to spend it:\n")
    w("1. **RQ1.** How does test accuracy grow with the number of labeled nodes?")
    w("2. **RQ2.** Does active selection beat random selection, and do graph-aware or diversity-aware strategies beat plain uncertainty sampling?")
    w("3. **RQ3.** Does semi-supervised learning (pseudo-labels) add more than active learning, and do the two combine?")
    w("4. **RQ4.** Are GNN explanations faithful and stable, and do they depend on how the labels were chosen?\n")
    w("## 2. Related work *(write)*\n")
    w("One or two sentences each, with citations: GNNs on large graphs [1-4]; active learning by uncertainty, coverage and diversity [5, 6]; pseudo-labeling [7]; explaining GNN predictions [8].\n")

    w("## 3. Dataset, profile and setup\n")
    if a.dataset == "ogbn-products":
        w(_md_table(pd.DataFrame(PRODUCTS_FACTS, columns=["Property", "Value"])) + "\n")
        w("Source: [OGB node property prediction](https://ogb.stanford.edu/docs/nodeprop/#ogbn-products). "
          "The split is by sales rank, so the test set (long-tail products) differs in distribution from the training set (best sellers).\n")
    else:
        w(f"Dataset: `{a.dataset}`.\n")
    if prof is not None:
        P = dict(zip(prof.metric, prof.value))
        w(f"Measured profile: {int(P['nodes']):,} nodes, {int(P['classes'])} classes, label pool {int(P['pool']):,} ({P['pool_share_of_nodes']:.1%} of nodes), test {int(P['test']):,}. "
          f"Edge homophily {P['edge_homophily']:.2f}. Class-prior shift between pool and test (total variation) {P['class_prior_TV_pool_vs_test']:.3f}; "
          f"a linear classifier separates pool nodes from test nodes with AUC {P['pool_vs_test_domain_AUC']:.2f} "
          "(0.5 means indistinguishable, 1.0 means fully separable), so " +
          ("the pool is not representative of the test set by features." if P["pool_vs_test_domain_AUC"] > 0.65 else "pool and test look alike by features.") + " "
          f"Median degree is {P['degree_median_pool']:.0f} in the pool and {P['degree_median_test']:.0f} in the test set. "
          + (f"**{int(P['classes_absent_from_pool'])} classes never occur in the label pool, so no method can exceed {P['accuracy_ceiling_from_label_coverage']:.1%} test accuracy.**"
             if P.get("classes_absent_from_pool", 0) > 0 else "Every test class occurs in the label pool.") + "\n")
        w("![Dataset profile](figures/profile.png)\n")
    w(f"Label budgets: {', '.join(str(int(b)) for b in budgets)} labeled nodes"
      + (f" (up to {df.pool_frac.max():.1%} of the label pool)" if "pool_frac" in df else "")
      + f". Strategies: {', '.join(sorted(df.strategy.unique()))}. Semi-supervised modes: {', '.join(sorted(df.ssl.unique()))}. Seeds: {seeds}.\n")
    if base is not None:
        w("Baselines trained on all pool labels (Gate 1):\n")
        w(_md_table(base[[c for c in ["model", "n_train", "test_acc", "published_test_acc", "gap_to_published", "gate1", "test_macro_f1", "fit_seconds"] if c in base]]) + "\n")

    w("## 4. Methods\n")
    w("- **Model.** A SIGN-style network: an MLP on the concatenation of node features and their 1- and 2-hop propagated averages, trained from scratch at every round with a fixed recipe. A 2-layer GraphSAGE with neighbour sampling serves as a second model.")
    w("- **Selection.** Random; entropy and margin (model uncertainty); degree and PageRank (structure only); core-set (k-center greedy on embeddings); BADGE (k-means++ on gradient embeddings). "
      "Beyond the proposal: *balanced entropy* (round robin over predicted classes), *cluster-margin* (uncertain nodes spread over embedding clusters) *AGE* (entropy, density and PageRank with time-varying weights), *BALD* (mutual information from MC-dropout, which separates overlapping classes from model disagreement), *TypiClust* (the most typical node of each under-labeled cluster, model-free, for tiny budgets), *switch* (TypiClust until a set number of labels per class, then margin) and *shift-margin* (margin weighted by how much a node resembles the test distribution, from a features-only pool-vs-test classifier). Core-set, BADGE, cluster-margin, AGE and TypiClust choose from a candidate subset for speed.")
    w("- **Semi-supervised learning.** Pseudo-labels are capped per class at a multiple of that class's real label count. The default *balanced* mode fills each class's cap with its own most confident predictions; the *threshold* mode keeps only predictions above a global confidence threshold. Pseudo-labels come from the label pool, or (transductive variant) from every unlabeled node. The model is retrained on real plus pseudo labels. Random selection buys the same nodes with and without pseudo-labels, so the effect of semi-supervision is measured on paired sets.")
    w("- **Correct & Smooth.** A training-free post-processing step that spreads the model's errors on labeled nodes over the graph and then smooths the corrected predictions, using only the bought labels; both propagation strengths are fixed at 0.8, not tuned.")
    w("- **Explanations.** A 2-layer GCN trained on sampled neighbourhoods of the bought labels is explained with GNNExplainer (edge mask only), saliency and integrated gradients over edge weights. Each node's neighbourhood is sampled once with a fixed seed. Four references are evaluated with the same metrics: random edges, the edges touching the node (1-hop), and a deterministic leave-one-edge-out occlusion ranking. Two stability controls separate explainer noise from model change: the same model explained twice, and an untrained model.\n")

    w("## 5. Protocol and integrity checks\n")
    w("- Labels come only from a label oracle that refuses nodes outside the pool and repeat purchases; every result checks that purchased labels equal the budget.")
    w("- Every strategy starts from the same random labeled set within a seed. Training seeds depend only on the seed and label count, so runs are paired.")
    w("- No validation labels are used for tuning or early stopping, so validation never adds to the budget. The test set is used only for reporting.")
    w("- Results are only resumed when the training configuration hash matches, so edited settings never mix with old rows silently.\n")
    if sanity is not None:
        w(_md_table(sanity) + "\n")

    w("## 6. Results\n")
    w("### 6.1 RQ1: accuracy versus label budget\n")
    r = summ[summ.run == "random"].sort_values("n_labeled")
    if len(r) >= 2:
        f0, f1 = r.iloc[0], r.iloc[-1]
        mid = r.iloc[len(r) // 2]
        share = (mid.acc_mean - f0.acc_mean) / (f1.acc_mean - f0.acc_mean) if f1.acc_mean > f0.acc_mean else float("nan")
        w(f"With random selection, test accuracy rises from {f0.acc_mean:.1%} at {int(f0.n_labeled)} labels to {f1.acc_mean:.1%} at {int(f1.n_labeled)} labels "
          f"(mean over {int(f1.n_seeds)} seeds). " + (f"{share:.0%} of that gain is already reached at {int(mid.n_labeled)} labels." if not pd.isna(share) else "") + "\n")
    w("![Learning curves](figures/learning_curves.png)\n")

    w("### 6.2 RQ2: active selection versus random\n")
    if prim is not None and len(prim) and "mean_diff_pts" in prim:
        q = prim.iloc[0]
        when = ("declared **before** any results existed" if q.get("declared_before_results", False) else
                "declared **after** results already existed, so it should be read as exploratory") if "declared_at" in prim else "no declaration file found"
        sig = "significant" if q.ttest_p < 0.05 else "not significant"
        w(f"**Primary comparison** (`{q.primary}`; {when}): {q.mean_diff_pts:+.2f} points versus random "
          f"(95% CI {q.ci95_lo_pts:+.2f} to {q.ci95_hi_pts:+.2f}; d = {q.cohen_dz:.2f}; t-test p = {_p(q.ttest_p)}, exact permutation p = {_p(q.perm_p)}; {int(q.n_seeds)} seeds): {sig}. "
          "Because it was named in advance, this one test needs no multiple-comparison correction; everything else below is exploratory.\n")
        if "looks" in prim and pd.notna(q.get("looks")):
            w(f"The comparison had been looked at before this analysis ({int(q.looks) - 1} earlier look(s), recorded in the declaration file). "
              f"Adjusted for {int(q.looks)} looks (Bonferroni): t-test p = {_p(q.ttest_p_adj_looks)}, exact permutation p = {_p(q.perm_p_adj_looks)}.\n")
    if aulc is not None:
        t = aulc.sort_values("aulc_log_mean", ascending=False)[["run", "aulc_log_mean", "aulc_log_std", "labels_to_match_random_at_ref", "savings_factor_at_ref"]]
        w("Area under the learning curve on a log-label axis (higher is better), the labels needed to match random's accuracy at the reference budget (second largest), "
          "and the label-savings factor (reference budget divided by labels needed; above 1 beats random):\n")
        w(_md_table(t, 4) + "\n")
    if stats is not None and len(stats):
        s = stats[(stats.n_labeled == stats.n_labeled.max()) & ~stats.run.str.endswith("+ssl")].copy()
        if len(s):
            w(f"Accuracy difference to random at the largest budget ({int(s.n_labeled.iloc[0])} labels), paired by seed, with 95% confidence interval, effect size and the Holm-corrected p-value:\n")
            for r_ in s.sort_values("mean_gap", ascending=False).itertuples():
                verdict = "significant after Holm correction" if (not pd.isna(r_.holm_p) and r_.holm_p < 0.05) else "not significant after Holm correction"
                w(f"- **{r_.run}**: {100 * r_.mean_gap:+.2f} points (95% CI {100 * r_.ci95_lo:+.2f} to {100 * r_.ci95_hi:+.2f}; d = {r_.cohen_dz:.2f}; "
                  f"raw t-test p = {_p(r_.ttest_p)}, Holm p = {_p(r_.holm_p)}, {int(r_.n_seeds)} seeds): {verdict}.")
            mp = stats.min_p.iloc[0]
            w(f"\nWith {int(s.n_seeds.iloc[0])} seeds the smallest p-value an exact rank or permutation test can give is {mp:.4f}"
              + (", so those tests cannot reach 0.05 and the t-test is the only usable one; use more seeds for a firm conclusion." if mp > 0.05 else ".") + "\n")
    if pw is not None and len(pw):
        k0 = pw.iloc[0]
        w(f"**Statistical power.** With {int(k0.n_seeds)} seeds and {int(k0.comparisons)} comparisons, a paired t-test at 80% power and Bonferroni-corrected alpha can only detect true gains of about "
          f"{pw.min_detectable_pts_bonferroni.median():.1f} points (median over strategies; {pw.min_detectable_pts.median():.1f} points without correction). "
          f"Detecting a 1-point gain would need about {pw.seeds_for_1pt_bonferroni.median():.0f} seeds. "
          "A non-significant result below that size is therefore not evidence that a strategy does nothing.\n")
        w(_md_table(pw[["run", "n_seeds", "sd_of_paired_gap", "min_detectable_pts_bonferroni", "seeds_for_1pt_bonferroni", "seeds_for_half_pt_bonferroni"]], 3) + "\n")
    if ranks is not None and len(ranks):
        w(f"Mean rank across all {int(ranks.n_blocks.iloc[0])} (seed, budget) blocks, 1 = best (Friedman test across strategies: p = {_p(ranks.friedman_p.iloc[0])}):\n")
        w(_md_table(ranks[["run", "mean_rank"]], 2) + "\n")
    w("![Gain over random](figures/gap_to_random.png)\n")

    w("### 6.3 What each strategy bought\n")
    if setd is not None:
        last_b = setd.budget.max()
        t = setd[setd.budget == last_b].groupby("strategy")[["classes_with_5plus", "class_entropy_norm", "js_to_test_prior", "redundancy_ratio", "degree_percentile", "spread_ratio"]].mean().reset_index()
        w(f"Properties of the labeled set at {int(last_b)} labels (true labels are used here for diagnosis only). "
          "Redundancy ratio is labeled neighbours per node relative to a random set of the same size; spread ratio is feature-space spread relative to random (below 1 means more redundant).\n")
        w(_md_table(t, 3) + "\n")
        w("![Bought-set diagnostics](figures/setdiag.png)\n")
    else:
        w("*(Run the bought-set diagnostics step.)*\n")

    if trs is not None and len(trs):
        w("**Do the labels transfer to other models?** The labels were chosen with the model named in `chosen_with`; here other models are trained on exactly those labels. "
          "Gain over random in accuracy points with a 95% interval over seeds. A gain only for the selecting model means the strategy is fitting that model, not finding generally useful nodes:\n")
        w(_md_table(trs[["strategy", "evaluated_with", "chosen_with", "mean_gap_pts", "ci_lo", "ci_hi", "n_seeds"]], 2) + "\n")
        w("![Label transfer](figures/transfer.png)\n")
    w("### 6.4 RQ3: semi-supervised learning and its combination with active learning\n")
    if ab is not None:
        piv = ab.pivot_table(index="condition", columns="n_labeled", values="acc_mean", sort=False).reset_index()
        piv.columns = ["condition"] + [f"{int(c)} labels" for c in piv.columns[1:]]
        w(_md_table(piv, 4) + "\n")
        for n_, g_ in ab.groupby("n_labeled"):
            best = g_.sort_values("acc_mean", ascending=False).iloc[0]
            w(f"- At {int(n_)} labels the best condition is **{best.condition}** ({best.acc_mean:.1%}).")
        w("")
        w("![Ablation](figures/ablation.png)\n")
    if cal is not None:
        w("Calibration (expected calibration error, lower is better) of the model trained on each strategy's labels. Pseudo-label quality depends on calibration, so a strategy that changes calibration changes how well semi-supervision works:\n")
        w(_md_table(cal[["strategy", "n", "test_acc", "mean_confidence", "ece"]], 4) + "\n")
    if grid is not None:
        best = grid.sort_values("gain", ascending=False).iloc[0]
        worst = grid.sort_values("gain").iloc[0]
        w(f"Across the pseudo-label grid (threshold x per-class cap) the best setting was {best.strategy}, threshold {best.thr}, cap {best.ratio:g}x: {100 * best.gain:+.2f} points "
          f"(pseudo-label precision {best.pl_precision:.1%}); the worst was {worst.strategy}, threshold {worst.thr}, cap {worst.ratio:g}x: {100 * worst.gain:+.2f} points.\n")
        w("![Pseudo-label analysis](figures/ssl_analysis.png)\n")

    if csd is not None and len(csd):
        last_n = csd.n_labeled.max()
        c_ = csd[csd.n_labeled == last_n]
        rnd = c_[c_.strategy == "random"]
        w("**Correct & Smooth.** Gain from the post-processing step, and the gain of each strategy over random before and after it. "
          "A negative interaction means active learning and C&S fix partly the same errors:\n")
        w(_md_table(csd[["strategy", "n_labeled", "acc", "acc_cs", "cs_gain_pts", "cs_gain_lo", "cs_gain_hi", "gap_to_random_raw_pts", "gap_to_random_cs_pts", "interaction_pts"]], 2) + "\n")
        if len(rnd):
            w(f"At {int(last_n)} labels C&S adds {rnd.cs_gain_pts.iloc[0]:+.2f} points to random selection; the mean interaction over strategies is {c_[c_.strategy != 'random'].interaction_pts.mean():+.2f} points.\n")
        w("![Correct & Smooth](figures/cs.png)\n")
    if scope is not None and len(scope):
        ds = scope.dataset.iloc[0] if "dataset" in scope else "the shift-study dataset"
        last_n = scope.n_labeled.max()
        w(f"**Shift study** (run on `{ds}`). Gain from pseudo-labels over no pseudo-labels, per setting (scope = where pseudo-labels come from; mode = threshold or class-balanced), at {int(last_n)} labels:\n")
        w(_md_table(scope[scope.n_labeled == last_n][["strategy", "setting", "acc", "gain_over_no_pseudo_pts", "gain_lo", "gain_hi", "n_seeds"]], 2) + "\n")
        w("![Shift study](figures/shift_study.png)\n")

    w("### 6.5 Per-class accuracy and node degree\n")
    if os.path.exists(f"{F}/per_class.png"):
        w("![Per-class accuracy](figures/per_class.png)\n")
        w("![Accuracy by degree](figures/by_degree.png)\n")
        w("*(Write: which classes and which node-degree groups benefit or lose, and why.)*\n")

    w("### 6.6 RQ4: faithfulness and stability of explanations\n")
    if ex_s is not None:
        cols = [c for c in ["strategy", "budget", "gcn_acc", "flip_top", "flip_rand", "flip_hop1", "flip_occ", "keep_top", "keep_rand", "keep_hop1", "keep_occ", "drop_wilcoxon_p"] if c in ex_s]
        w("Fidelity of the top-k edges of GNNExplainer against references. *flip* is the share of predictions that change when the edges are removed (necessity); "
          "*keep* is the share that survive when only those edges remain (sufficiency). *rand* removes or keeps random edges, *hop1* the edges touching the node, *occ* a leave-one-edge-out ranking:\n")
        w(_md_table(ex_s[cols], 3) + "\n")
        ft, fr, fo, fh = ex_s.flip_top.mean(), ex_s.flip_rand.mean(), (ex_s.flip_occ.mean() if "flip_occ" in ex_s else np.nan), (ex_s.flip_hop1.mean() if "flip_hop1" in ex_s else np.nan)
        w(f"Averaged over conditions, removing GNNExplainer's top edges flips {ft:.1%} of predictions, random edges {fr:.1%}, 1-hop edges {fh:.1%} and the occlusion ranking {fo:.1%}. "
          + ("The occlusion ranking is far above random, so these metrics can detect a good ranking; "
             if not np.isnan(fo) and fo > fr + 0.05 else "") +
          ("GNNExplainer is **not better than random edges** in this setting and should not be presented as faithful without further evidence.\n"
           if ft <= fr + 0.01 else "GNNExplainer's top edges are more necessary than random edges.\n"))
    if em is not None and len(em):
        w("Every explainer under both evaluation protocols: *remove* deletes edges (degrees renormalised), *mask* zeroes their messages (what GNNExplainer optimises). "
          "Averages over nodes, models and budgets:\n")
        w(_md_table(em[["method", "protocol", "flip", "keep", "drop", "drop_vs_random_p", "necessity_rank"]], 3) + "\n")
        rr = em[em.protocol == "remove"].set_index("method").necessity_rank
        mm = em[em.protocol == "mask"].set_index("method").necessity_rank
        same = bool((rr.sort_index() == mm.sort_index()).all())
        best = em[em.protocol == "remove"].sort_values("flip", ascending=False).method.iloc[0]
        w(f"The ranking of explainers is {'identical' if same else 'different'} under the two protocols; the most necessary edges come from **{best}**. "
          + ("GNNExplainer is below random edges under both protocols, so the protocol mismatch does not explain its weakness.\n"
             if (em[em.method == "GNNExplainer"].flip.values <= em[em.method == "random edges"].flip.values + 0.01).all() else "\n"))
        w("![Explainers under two protocols](explain/explain_methods.png)\n")
    if ex_st is not None:
        w("Stability: overlap of top-ranked edge sets (Jaccard) against the overlap expected by chance, with the Spearman correlation of the full edge rankings:\n")
        g_ = ex_st.groupby("kind")[["jaccard", "chance", "spearman"]].mean().reset_index()
        g_["times_chance"] = g_.jaccard / g_.chance
        w(_md_table(g_, 3) + "\n")
        rs = g_[g_.kind == "same model, explainer restarted"]
        bs = g_[g_.kind == "between training seeds"]
        if len(rs) and len(bs):
            w(f"The *same model explained twice* reaches Jaccard {rs.jaccard.iloc[0]:.2f}, the ceiling for any stability claim; models trained with different seeds reach {bs.jaccard.iloc[0]:.2f}. "
              "Instability below the ceiling comes from the model, instability up to the ceiling comes from the explainer itself.\n")
    if ex_san is not None and len(ex_san):
        w(f"Sanity check (untrained model): explanations of a randomly initialised model agree with those of the trained model at Jaccard {ex_san.jaccard.mean():.2f} "
          f"(chance {ex_san.chance.mean():.2f}), Spearman {ex_san.spearman.mean():.2f}. High agreement would mean the explainer is describing the graph, not the model.\n")
    if ex_s is not None:
        w("![Fidelity](explain/explain_fidelity.png)\n")
        w("![Stability](explain/explain_stability.png)\n")
    else:
        w("*(Run the explainability step.)*\n")

    w("### 6.7 Learning-curve fits\n")
    if fit is not None:
        t = fit[["run", "asymptote", "asymptote_lo", "asymptote_hi", "exponent_c", "projected_acc", "projected_lo", "projected_hi", "projected_at"]]
        w("Power-law fits (accuracy = a - b n^-c) to the mean curves with a bootstrap over seeds. With only a handful of budgets the asymptote is poorly identified (note the wide intervals); treat projections as indicative:\n")
        w(_md_table(t, 3) + "\n")
        w("![Curve fits](figures/curvefit.png)\n")
    else:
        w("*(Run the curve-fit step.)*\n")

    w("### 6.8 Robustness\n")
    if rob is not None and robs is not None:
        w("Do conclusions survive a different network or noisy labels? Kendall tau compares the ranking of strategies with the default setting; 'same sign' is the share of strategies whose gain over random keeps its sign:\n")
        w(_md_table(robs, 3) + "\n")
        w("![Robustness](figures/robustness.png)\n")
    else:
        w("*(Run the robustness step.)*\n")

    w("### 6.9 Cost\n")
    c = df.groupby(["strategy", "ssl", "seed"])[["train_time", "select_time"]].sum().groupby(["strategy", "ssl"]).mean().reset_index()
    c.columns = ["strategy", "ssl", "train seconds per run", "selection seconds per run"]
    w(_md_table(c.sort_values("selection seconds per run"), 1) + "\n")
    w("![Cost](figures/cost.png)\n")

    w("## 7. Analysis *(write)*\n")
    w("Explain why methods win or lose: class imbalance, node degree, the sales-rank distribution shift, redundancy in uncertainty sampling, calibration and pseudo-label precision, the cost-versus-gain trade-off. Tie each claim to a figure or table above.\n")
    w("## 8. Limitations\n")
    w("- One main dataset and one domain, so conclusions may not transfer to other graphs.")
    w("- Coarse top-level labels; some classes are inherently ambiguous.")
    w("- The sales-rank split mixes \"few labels\" with distribution shift, so a gap cannot be blamed on one cause alone.")
    w(f"- A single model family for the main grid and {seeds} seeds; small differences are within seed noise, and exact rank tests need at least 6 seeds to reach 0.05.")
    w("- Power is limited: the number of seeds sets the smallest gain that can be detected after correction (see 6.2); report effect sizes with intervals, not only p-values.")
    w("- Strategies are chosen with a SIGN-style model but explained with a GCN; the labels, not the explained model, are what is shared.")
    w("- GNNExplainer is a stochastic optimisation whose soft-mask objective differs from the hard edge removal used to test it; see the controls above.")
    w("- In the main grid pseudo-labels come only from the label pool; the shift study tests the transductive variant.")
    w("- Correct & Smooth uses fixed propagation strengths (no validation labels allowed), so its gain is a lower bound on a tuned version.")
    w("- The shift study in quick mode runs on a synthetic graph built to mimic the sales-rank split; it shows the mechanism, not the size of the effect on ogbn-products.")
    w("- Budgets near the pool size leave no room to choose, so every strategy converges; budgets here are capped well below it.\n")
    w("## 9. Conclusion *(write)*\n")
    w("One short paragraph per research question, using the numbers above.\n")
    w("## References\n")
    w(REFERENCES)

    md = "\n".join(L)
    path = os.path.join(d, "REPORT.md")
    open(path, "w").write(md)
    html = _html(md, d)
    if html:
        open(os.path.join(d, "REPORT.html"), "w").write(html)
    print(f"wrote {path}" + (" and REPORT.html (self-contained, open in a browser and print to PDF)" if html else " (install the 'markdown' package for an HTML version)"))
    return md


if __name__ == "__main__":
    report_main()
