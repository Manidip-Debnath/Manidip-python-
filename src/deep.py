"""Deeper analyses that explain WHY strategies win or lose.

profile_main   dataset profile: class-prior shift, degree shift, homophily, and how separable pool and test are
setdiag_main   quality of the labels each strategy bought: class coverage, redundancy, degree bias, feature spread
ssl_main       calibration, pseudo-label precision versus threshold, and the pseudo-label (threshold x cap) grid
curvefit_main  power-law fit of each learning curve with a bootstrap over seeds (extrapolation is indicative only)
robust_main    do conclusions survive other hyperparameters, batch sizes and noisy labels?
transfer_main  do labels chosen with one model help other models?
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.optimize import curve_fit
from scipy.spatial.distance import jensenshannon

from .data import cached_features, centrality, domain_scores, label_ceiling, load_dataset
from .learners import TrainCfg, make_learner
from .run import parse_budgets
from .pseudo import pseudo_labels


def _dev(d):
    return "cuda" if d == "auto" and torch.cuda.is_available() else ("cpu" if d == "auto" else d)


def _prior(y, C):
    c = np.bincount(y, minlength=C).astype(float)
    return c / c.sum()


def _same_label_neighbours(g, rows_per_chunk=200_000):
    """Per node: number of neighbours with the same label, and degree. Chunked over rows, so ogbn-products
    (124M edge entries) never needs edge-length temporary arrays (the old version built three, about 3 GB)."""
    A = g.adj.tocsr()
    y = g.y.numpy()
    N = A.shape[0]
    deg = np.diff(A.indptr)
    same = np.zeros(N)
    for s in range(0, N, rows_per_chunk):
        e = min(N, s + rows_per_chunk)
        lo, hi = A.indptr[s], A.indptr[e]
        r = np.repeat(np.arange(s, e), deg[s:e])
        same[s:e] = np.bincount(r - s, weights=(y[r] == y[A.indices[lo:hi]]), minlength=e - s)
    return same, deg


# --------------------------------------------------------------------------- dataset profile
def profile_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--shift_sample", type=int, default=20000)
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    y, C, N = g.y.numpy(), g.num_classes, g.num_nodes
    pool, test = g.pool_idx, g.test_idx
    pp, pt = _prior(y[pool], C), _prior(y[test], C)
    deg = np.asarray(g.adj.sum(1)).ravel()
    same_n, deg_n = _same_label_neighbours(g)
    node_h = same_n / np.maximum(deg_n, 1)
    edge_h = float(same_n.sum() / max(deg_n.sum(), 1))

    _, auc = domain_scores(g, cached_features(g, 2), sample=a.shift_sample)  # same classifier the shift-aware strategy uses
    info = {
        "nodes": N, "edges_directed": int(g.adj.nnz), "classes": C, "pool": len(pool), "valid": len(g.valid_idx), "test": len(test),
        "pool_share_of_nodes": len(pool) / N, "class_prior_TV_pool_vs_test": 0.5 * float(np.abs(pp - pt).sum()),
        "class_prior_JS_pool_vs_test": float(jensenshannon(pp, pt, base=2) ** 2),
        "edge_homophily": edge_h, "node_homophily_pool": float(node_h[pool].mean()), "node_homophily_test": float(node_h[test].mean()),
        "degree_median_pool": float(np.median(deg[pool])), "degree_median_test": float(np.median(deg[test])),
        "degree_mean_pool": float(deg[pool].mean()), "degree_mean_test": float(deg[test].mean()),
        "isolated_share_pool": float((deg[pool] == 0).mean()), "isolated_share_test": float((deg[test] == 0).mean()),
        "pool_vs_test_domain_AUC": auc, "largest_class_share_pool": float(pp.max()), "smallest_class_share_pool": float(pp.min()),
        "classes_absent_from_pool": int((pp == 0).sum()),
        "accuracy_ceiling_from_label_coverage": label_ceiling(g),
        "smallest_class_count_in_pool": int(np.bincount(y[pool], minlength=C).min()),
    }
    pd.DataFrame({"metric": list(info), "value": list(info.values())}).to_csv(os.path.join(a.outdir, "profile.csv"), index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    o = np.argsort(-pp)
    ax[0].bar(np.arange(C) - 0.2, pp[o], 0.4, label="label pool"); ax[0].bar(np.arange(C) + 0.2, pt[o], 0.4, label="test")
    ax[0].set_yscale("log"); ax[0].set_xlabel("class (sorted by pool frequency)"); ax[0].set_ylabel("share")
    ax[0].set_title(f"Class prior shift (TV distance {info['class_prior_TV_pool_vs_test']:.3f})", fontsize=10); ax[0].legend(fontsize=8)
    ax[1].hist(np.log10(deg[pool] + 1), bins=40, alpha=0.6, density=True, label="pool")
    ax[1].hist(np.log10(deg[test] + 1), bins=40, alpha=0.6, density=True, label="test")
    ax[1].set_xlabel("log10(degree + 1)"); ax[1].set_title("Degree distribution", fontsize=10); ax[1].legend(fontsize=8)
    dt = deg[test]
    grp = np.minimum((pd.Series(dt).rank(method="first").values - 1) * 5 // len(dt), 4).astype(int)  # five equal-size degree groups
    labels = [f"{int(dt[grp == k].min())}-{int(dt[grp == k].max())}" for k in range(5)]
    ax[2].bar(range(5), [node_h[test][grp == k].mean() for k in range(5)])
    ax[2].set_xticks(range(5)); ax[2].set_xticklabels(labels, fontsize=7)
    ax[2].set_xlabel("node degree range (test nodes)"); ax[2].set_ylabel("share of neighbours with the same class")
    ax[2].set_title(f"Homophily by degree (overall edge homophily {info['edge_homophily']:.2f})", fontsize=10)
    for x_ in ax: x_.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "profile.png"), dpi=160); plt.close(fig)
    print(pd.DataFrame({"metric": list(info), "value": [round(v, 4) if isinstance(v, float) else v for v in info.values()]}).to_string(index=False))
    return info


# --------------------------------------------------------------------------- what did each strategy buy?
def setdiag_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--selected_dir", default="results/selected")
    p.add_argument("--model", default="sign")
    p.add_argument("--strategies", default="random,entropy,margin")
    p.add_argument("--budgets", default="500,2000")
    p.add_argument("--sel_seeds", default="0,1,2")
    p.add_argument("--outdir", default="results/figures")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    y, C = g.y.numpy(), g.num_classes
    pool, test = g.pool_idx, g.test_idx
    A = g.adj.tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    pr = centrality(g)["pagerank"]
    deg_pct = pd.Series(deg[pool]).rank(pct=True).values
    pr_pct = pd.Series(pr[pool]).rank(pct=True).values
    pos = {int(v): i for i, v in enumerate(pool)}
    X0 = cached_features(g, 0)
    pp, pt = _prior(y[pool], C), _prior(y[test], C)
    rng = np.random.default_rng(0)
    budgets = parse_budgets(a.budgets, g.num_nodes, len(pool))

    def spread(idx):
        s = idx if len(idx) <= 1000 else rng.choice(idx, 1000, replace=False)
        x = X0[torch.from_numpy(s)]
        return float(torch.cdist(x, x).sum() / (len(s) * (len(s) - 1)))

    def induced(idx):
        return float(A[idx][:, idx].nnz) / len(idx)

    rows = []
    for s in a.strategies.split(","):
        for seed in [int(v) for v in a.sel_seeds.split(",")]:
            f = os.path.join(a.selected_dir, f"{g.name}_{a.model}_{s}_none_s{seed}.npy")
            if not os.path.exists(f):
                continue
            bought = np.load(f)
            for b in budgets:
                if b > len(bought):
                    continue
                sel = bought[:b]
                rnd = rng.choice(pool, b, replace=False)
                cnt = np.bincount(y[sel], minlength=C)
                pr_sel = cnt / cnt.sum()
                nz = pr_sel[pr_sel > 0]
                rows.append(dict(strategy=s, seed=seed, budget=b,
                                 classes_with_5plus=int((cnt >= 5).sum()), classes_total=C,
                                 class_entropy_norm=float(-(nz * np.log(nz)).sum() / np.log(C)),
                                 js_to_pool_prior=float(jensenshannon(pr_sel, pp, base=2) ** 2),
                                 js_to_test_prior=float(jensenshannon(pr_sel, pt, base=2) ** 2),
                                 induced_edges_per_node=induced(sel), induced_edges_random=induced(rnd),
                                 degree_percentile=float(deg_pct[[pos[int(v)] for v in sel]].mean()),
                                 pagerank_percentile=float(pr_pct[[pos[int(v)] for v in sel]].mean()),
                                 feature_spread=spread(sel), feature_spread_random=spread(rnd)))
    d = pd.DataFrame(rows)
    if d.empty:
        print("no selected-node files found; run the main experiment first")
        return d
    d["redundancy_ratio"] = d.induced_edges_per_node / d.induced_edges_random.replace(0, np.nan)
    d["spread_ratio"] = d.feature_spread / d.feature_spread_random
    d.to_csv(os.path.join(a.outdir, "setdiag.csv"), index=False)
    agg = d.groupby(["strategy", "budget"])[["classes_with_5plus", "class_entropy_norm", "js_to_test_prior", "redundancy_ratio",
                                              "degree_percentile", "spread_ratio"]].mean().reset_index()
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    panels = [("classes_with_5plus", f"classes with at least 5 labels (of {C})"), ("class_entropy_norm", "class balance (normalised entropy)"),
              ("js_to_test_prior", "divergence from the test class prior (lower = closer)"),
              ("redundancy_ratio", "labeled neighbours per node vs random (1 = like random)"),
              ("degree_percentile", "mean degree percentile of bought nodes (0.5 = like random)"),
              ("spread_ratio", "feature-space spread vs random (below 1 = redundant)")]
    for x_, (c, t) in zip(ax.ravel(), panels):
        for s, dd in agg.groupby("strategy"):
            x_.plot(dd.budget, dd[c], "o-", label=s)
        x_.set_xscale("log"); x_.set_title(t, fontsize=9); x_.grid(alpha=0.3); x_.set_xlabel("labeled nodes")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "setdiag.png"), dpi=160); plt.close(fig)
    print(agg.round(3).to_string(index=False))
    return d


# --------------------------------------------------------------------------- calibration and pseudo-labels
def _ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    out, rel = 0.0, []
    for k in range(bins):
        m = idx == k
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
            rel.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return float(out), rel


def ssl_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--selected_dir", default="results/selected")
    p.add_argument("--model", default="sign")
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--strategies", default="random,entropy")
    p.add_argument("--budget", default="2000")
    p.add_argument("--sel_seed", type=int, default=0)
    p.add_argument("--thr_grid", default="0.7,0.8,0.9,0.95")
    p.add_argument("--ratio_grid", default="1,2,4")
    p.add_argument("--ssl_mode", default="balanced", choices=["balanced", "threshold"])
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--min_steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--outdir", default="results/figures")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    n = parse_budgets(a.budget, g.num_nodes, len(g.pool_idx))[0]
    y = g.y.numpy()
    cfg = TrainCfg(a.hidden, a.dropout, a.lr, a.wd, a.epochs, a.min_steps, a.batch_size)
    learner = make_learner(a.model, g, cfg, _dev(a.device), a.hops)
    thr_grid, ratio_grid = [float(t) for t in a.thr_grid.split(",")], [float(r) for r in a.ratio_grid.split(",")]
    cal, rel_rows, curve, grid = [], [], [], []
    for s in a.strategies.split(","):
        bought = np.load(os.path.join(a.selected_dir, f"{g.name}_{a.model}_{s}_none_s{a.sel_seed}.npy"))[:n]
        by = y[bought]
        ts = a.sel_seed * 1_000_003 + n
        learner.fit(bought, by, None, ts)
        pt, _ = learner.predict(g.test_idx)
        conf, pred = pt.max(1), pt.argmax(1)
        ok = (pred == y[g.test_idx]).astype(float)
        ece, rel = _ece(conf, ok)
        cal.append(dict(strategy=s, n=n, test_acc=float(ok.mean()), mean_confidence=float(conf.mean()), ece=ece))
        rel_rows += [dict(strategy=s, confidence=c, accuracy=ac, count=ct) for c, ac, ct in rel]
        unl = np.setdiff1d(g.pool_idx, bought)
        pu, _ = learner.predict(unl)
        cu, au = pu.max(1), pu.argmax(1)
        for thr in np.r_[np.arange(0.5, 0.96, 0.05), 0.99]:
            m = cu >= thr
            curve.append(dict(strategy=s, thr=float(thr), coverage=float(m.mean()), precision=float((au[m] == y[unl][m]).mean()) if m.any() else np.nan))
        base = float(ok.mean())
        # Class-balanced mode ignores the threshold, so it is one column; the threshold mode is swept over thr_grid.
        settings = [("balanced", thr_grid[0], "balanced")] + [("threshold", t, f"thr {t:g}") for t in thr_grid]
        for mode, thr, label in settings:
            for ratio in ratio_grid:
                idx, pl = pseudo_labels(pu, unl, by, g.num_classes, thr, ratio, mode)
                if len(idx):
                    learner.fit(np.r_[bought, idx], np.r_[by, pl], None, ts + 1)
                    acc = float((learner.predict(g.test_idx, argmax_only=True)[0] == y[g.test_idx]).mean())
                else:
                    acc = base
                grid.append(dict(strategy=s, mode=mode, setting=label, thr=thr if mode == "threshold" else np.nan, ratio=ratio, n_pseudo=len(idx), pl_precision=float((pl == y[idx]).mean()) if len(idx) else np.nan,
                                 test_acc=acc, base_acc=base, gain=acc - base))
        print(f"  {s}: acc {base:.4f}, ECE {ece:.4f}", flush=True)
    for name, rows in [("calibration", cal), ("reliability", rel_rows), ("pl_curve", curve), ("ssl_grid", grid)]:
        pd.DataFrame(rows).to_csv(os.path.join(a.outdir, f"{name}.csv"), index=False)
    cal, rel_df, cur, gr = (pd.DataFrame(x) for x in (cal, rel_rows, curve, grid))
    S = list(cal.strategy)
    fig, ax = plt.subplots(1, 2 + len(S), figsize=(4.2 * (2 + len(S)), 4))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    for s in S:
        d = rel_df[rel_df.strategy == s]; ax[0].plot(d.confidence, d.accuracy, "o-", ms=4, label=f"{s} (ECE {cal[cal.strategy == s].ece.iloc[0]:.3f})")
    ax[0].set_xlabel("confidence"); ax[0].set_ylabel("accuracy"); ax[0].set_title("Calibration on test nodes", fontsize=10); ax[0].legend(fontsize=8)
    for s in S:
        d = cur[cur.strategy == s]
        ax[1].plot(d.thr, d.precision, "o-", ms=3, label=f"{s}: precision"); ax[1].plot(d.thr, d.coverage, "s--", ms=3, label=f"{s}: coverage")
    ax[1].set_xlabel("confidence threshold"); ax[1].set_title("Pseudo-label precision and coverage (unlabeled pool)", fontsize=10); ax[1].legend(fontsize=7)
    for k, s in enumerate(S):
        d = gr[gr.strategy == s].pivot(index="ratio", columns="setting", values="gain") * 100
        d = d[[c for c in dict.fromkeys(gr.setting) if c in d.columns]]
        im = ax[2 + k].imshow(d.values, cmap="RdBu", vmin=-max(1, np.abs(d.values).max()), vmax=max(1, np.abs(d.values).max()), aspect="auto")
        ax[2 + k].set_xticks(range(len(d.columns))); ax[2 + k].set_xticklabels(d.columns, fontsize=8); ax[2 + k].set_yticks(range(len(d.index))); ax[2 + k].set_yticklabels(d.index)
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax[2 + k].text(j, i, f"{d.values[i, j]:+.1f}", ha="center", va="center", fontsize=8)
        ax[2 + k].set_xlabel("pseudo-label rule"); ax[2 + k].set_ylabel("cap (x real labels per class)")
        ax[2 + k].set_title(f"{s}: accuracy gain from pseudo-labels (points)", fontsize=10)
    for x_ in ax[:2]: x_.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ssl_analysis.png"), dpi=160); plt.close(fig)
    print(cal.round(4).to_string(index=False))
    return cal, cur, gr


# --------------------------------------------------------------------------- learning-curve fits
def _pl(n, a, b, c):
    return a - b * np.power(n, -c)


def _fit(ns, accs):
    ns, accs = np.asarray(ns, float), np.asarray(accs, float)
    try:
        hi = max(1.0, accs.max() + 1e-3)
        pr, _ = curve_fit(_pl, ns, accs, p0=[min(hi, accs.max() + 0.05), 1.0, 0.3], bounds=([accs.max(), 0, 0.02], [hi, 1e4, 3.0]), maxfev=20000)
        return pr
    except Exception:
        return None


def curvefit_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("results_csv")
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--extrapolate", type=float, default=4.0, help="project this many times the largest budget")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = pd.read_csv(a.results_csv)
    df["run"] = df.strategy + np.where(df.ssl == "pseudo", "+ssl", "")
    budgets = sorted(df.n_labeled.unique())
    if len(budgets) < 4:
        print("need at least 4 budgets for a 3-parameter fit; skipping")
        return None
    rng = np.random.default_rng(0)
    rows, fig_data = [], {}
    for r, d in df.groupby("run"):
        piv = d.pivot_table(index="seed", columns="n_labeled", values="acc").dropna()
        if len(piv) < 2:
            continue
        mean = piv.mean().values
        pr = _fit(budgets, mean)
        if pr is None:
            continue
        pred = _pl(np.array(budgets, float), *pr)
        r2 = 1 - ((mean - pred) ** 2).sum() / max(((mean - mean.mean()) ** 2).sum(), 1e-12)
        target = budgets[-1] * a.extrapolate
        boots, bproj = [], []
        for _ in range(a.boot):
            sub = piv.iloc[rng.integers(0, len(piv), len(piv))].mean().values
            q = _fit(budgets, sub)
            if q is not None:
                boots.append(q[0]); bproj.append(_pl(target, *q))
        rows.append(dict(run=r, asymptote=pr[0], asymptote_lo=np.percentile(boots, 2.5) if boots else np.nan,
                         asymptote_hi=np.percentile(boots, 97.5) if boots else np.nan, scale_b=pr[1], exponent_c=pr[2], r2_on_mean_curve=r2,
                         projected_acc=_pl(target, *pr), projected_lo=np.percentile(bproj, 2.5) if bproj else np.nan,
                         projected_hi=np.percentile(bproj, 97.5) if bproj else np.nan, projected_at=int(target)))
        fig_data[r] = (mean, pr)
    out = pd.DataFrame(rows).sort_values("asymptote", ascending=False)
    out.to_csv(os.path.join(a.outdir, "curvefit.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    xs = np.geomspace(budgets[0], budgets[-1] * a.extrapolate, 100)
    for k, (r, (mean, pr)) in enumerate(fig_data.items()):
        c = f"C{k % 10}"
        ax.plot(budgets, mean, "o", color=c, ms=4); ax.plot(xs, _pl(xs, *pr), "--" if r.endswith("+ssl") else "-", color=c, lw=1, label=r)
    ax.axvline(budgets[-1], color="gray", lw=0.8); ax.set_xscale("log"); ax.set_xlabel("labeled nodes (log scale)"); ax.set_ylabel("test accuracy")
    ax.set_title("Power-law fits  acc = a - b n^-c  (right of the line: extrapolation, indicative only)", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "curvefit.png"), dpi=160); plt.close(fig)
    print(out.round(4).to_string(index=False))
    return out


# --------------------------------------------------------------------------- robustness
def robust_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--main_csv", required=True)
    p.add_argument("--robust_csv", required=True)
    p.add_argument("--names", default="", help="comma list naming the variants in the order they appear in the robust csv")
    p.add_argument("--outdir", default="results/figures")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    rb, mn = pd.read_csv(a.robust_csv), pd.read_csv(a.main_csv)
    order = list(dict.fromkeys(rb.cfg))
    names = [x for x in a.names.split(",") if x] or [f"variant {i + 1}" for i in range(len(order))]
    rb["variant"] = rb.cfg.map(dict(zip(order, names)))
    key = lambda d: set(zip(d.strategy, d.seed, d.n_labeled))
    mn = mn[(mn.ssl == "none") & mn.strategy.isin(set(rb.strategy)) & mn.seed.isin(set(rb.seed)) & mn.n_labeled.isin(set(rb.n_labeled))].copy()
    mn = mn.drop_duplicates(["strategy", "seed", "n_labeled"], keep="last")
    mn["variant"] = "default"
    d = pd.concat([mn, rb[rb.ssl == "none"]], ignore_index=True)
    last = d.n_labeled.max()
    rows = []
    for v, dv in d.groupby("variant", sort=False):
        base = dv[dv.strategy == "random"].set_index(["seed", "n_labeled"]).acc
        for (s, n), ds in dv.groupby(["strategy", "n_labeled"]):
            gap = (ds.set_index(["seed", "n_labeled"]).acc - base).dropna()
            rows.append(dict(variant=v, strategy=s, n_labeled=n, acc_mean=ds.acc.mean(), gap_to_random=gap.mean(), n_seeds=ds.seed.nunique()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.outdir, "robustness.csv"), index=False)
    fin = t[t.n_labeled == last].pivot(index="strategy", columns="variant", values="gap_to_random")
    fin = fin[["default"] + [c for c in fin.columns if c != "default"]]
    acc = t[t.n_labeled == last].pivot(index="strategy", columns="variant", values="acc_mean")[fin.columns]
    tau = {c: stats.kendalltau(acc["default"], acc[c]).statistic for c in acc.columns if c != "default"}
    sign = {c: float((np.sign(fin.drop("random", errors="ignore")["default"]) == np.sign(fin.drop("random", errors="ignore")[c])).mean()) for c in fin.columns if c != "default"}
    summary = pd.DataFrame({"variant": list(tau), "kendall_tau_vs_default": list(tau.values()), "same_sign_of_gap_as_default": [sign[c] for c in tau]})
    summary.to_csv(os.path.join(a.outdir, "robustness_summary.csv"), index=False)
    fig, ax = plt.subplots(figsize=(1.6 * fin.shape[1] + 3, 0.5 * fin.shape[0] + 2))
    m = max(0.01, np.nanmax(np.abs(fin.values)))
    im = ax.imshow(fin.values * 100, cmap="RdBu", vmin=-m * 100, vmax=m * 100, aspect="auto")
    ax.set_xticks(range(fin.shape[1])); ax.set_xticklabels(fin.columns, rotation=20, fontsize=8); ax.set_yticks(range(fin.shape[0])); ax.set_yticklabels(fin.index)
    for i in range(fin.shape[0]):
        for j in range(fin.shape[1]):
            ax.text(j, i, f"{fin.values[i, j] * 100:+.1f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"Accuracy gain over random at {last} labels (points), by setting", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "robustness.png"), dpi=160); plt.close(fig)
    print((fin * 100).round(2).to_string()); print(summary.round(3).to_string(index=False))
    return t, summary


# --------------------------------------------------------------------------- do the bought labels transfer to other models?
def transfer_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--selected_dir", default="results/selected")
    p.add_argument("--selected_model", default="sign", help="model that chose the labels")
    p.add_argument("--strategies", default="random,entropy,margin")
    p.add_argument("--budget", default="2000")
    p.add_argument("--sel_seeds", default="0,1,2")
    p.add_argument("--models", default="mlp,sign,sage", help="models trained on the bought labels")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--min_steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--outdir", default="results/figures")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    y = g.y.numpy()
    n = parse_budgets(a.budget, g.num_nodes, len(g.pool_idx))[0]
    cfg = TrainCfg(a.hidden, a.dropout, a.lr, a.wd, a.epochs, a.min_steps, a.batch_size)
    learners = {m: make_learner("sage" if m == "sage" else "sign", g, cfg, _dev(a.device), 0 if m == "mlp" else 2) for m in a.models.split(",")}
    rows = []
    for s in a.strategies.split(","):
        for seed in [int(v) for v in a.sel_seeds.split(",")]:
            f = os.path.join(a.selected_dir, f"{g.name}_{a.selected_model}_{s}_none_s{seed}.npy")
            if not os.path.exists(f):
                continue
            bought = np.load(f)[:n]
            for m, lr_ in learners.items():
                lr_.fit(bought, y[bought], None, seed * 1_000_003 + n)
                acc = float((lr_.predict(g.test_idx, argmax_only=True)[0] == y[g.test_idx]).mean())
                rows.append(dict(strategy=s, seed=seed, model=m, n=n, acc=acc))
        print(f"  {s} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.outdir, "transfer.csv"), index=False)
    if d.empty or "random" not in set(d.strategy):
        print("need random and at least one other strategy")
        return d
    base = d[d.strategy == "random"].set_index(["seed", "model"]).acc
    out = []
    for (s, m), dd in d[d.strategy != "random"].groupby(["strategy", "model"]):
        gap = (dd.set_index(["seed", "model"]).acc - base).dropna().values
        lo, hi = t_ci_(gap)
        out.append(dict(strategy=s, evaluated_with=m, chosen_with=a.selected_model, mean_gap_pts=100 * gap.mean(),
                        ci_lo=100 * lo, ci_hi=100 * hi, n_seeds=len(gap), same_model_as_selector=(m == a.selected_model)))
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(a.outdir, "transfer_summary.csv"), index=False)
    fig, ax = plt.subplots(figsize=(1.8 * len(learners) + 3, 4.2))
    strat = list(t.strategy.unique())
    w = 0.8 / len(strat)
    for j, s in enumerate(strat):
        dd = t[t.strategy == s].set_index("evaluated_with").loc[list(learners)]
        err = np.vstack([np.nan_to_num(dd.mean_gap_pts - dd.ci_lo), np.nan_to_num(dd.ci_hi - dd.mean_gap_pts)])
        ax.bar(np.arange(len(learners)) + (j - (len(strat) - 1) / 2) * w, dd.mean_gap_pts, w, yerr=err, capsize=3, label=s)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(learners))); ax.set_xticklabels([f"{m}{' (selector)' if m == a.selected_model else ''}" for m in learners])
    ax.set_ylabel("accuracy minus random (points)")
    ax.set_title(f"Labels chosen with {a.selected_model}: do they help other models? ({n} labels)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "transfer.png"), dpi=160); plt.close(fig)
    print(t.round(3).to_string(index=False))
    return d, t


def t_ci_(v, level=0.95):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - h, v.mean() + h


# --------------------------------------------------------------------------- Correct & Smooth
def cs_main(argv=None):
    """Effect of Correct & Smooth, and whether it overlaps with active learning: is the gain of a strategy over
    random smaller after C&S (they fix the same errors) or similar (they add up)?"""
    p = argparse.ArgumentParser()
    p.add_argument("results_csv")
    p.add_argument("--outdir", default="results/figures")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = pd.read_csv(a.results_csv)
    if "acc_cs" not in df or df.acc_cs.isna().all():
        print("no Correct & Smooth results (run the experiment with --cs)")
        return None
    df = df[df.ssl == "none"].copy()
    rows = []
    base = df[df.strategy == "random"].set_index(["seed", "n_labeled"])
    for (s, n), d in df.groupby(["strategy", "n_labeled"]):
        d = d.set_index(["seed", "n_labeled"])
        cs_gain = (d.acc_cs - d.acc).values
        lo, hi = t_ci_(cs_gain)
        g_raw = (d.acc - base.acc).dropna().values
        g_cs = (d.acc_cs - base.acc_cs).dropna().values
        inter = g_cs - g_raw
        rows.append(dict(strategy=s, n_labeled=n, acc=d.acc.mean(), acc_cs=d.acc_cs.mean(), cs_gain_pts=100 * cs_gain.mean(),
                         cs_gain_lo=100 * lo, cs_gain_hi=100 * hi, gap_to_random_raw_pts=100 * g_raw.mean(),
                         gap_to_random_cs_pts=100 * g_cs.mean(), interaction_pts=100 * inter.mean(),
                         interaction_p=stats.ttest_rel(g_cs, g_raw).pvalue if s != "random" and len(inter) > 1 and inter.std() > 0 else np.nan,
                         n_seeds=len(cs_gain)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.outdir, "cs.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    for s, d in t.groupby("strategy"):
        ax[0].plot(d.n_labeled, d.cs_gain_pts, "o-", ms=4, label=s)
        if s != "random":
            ax[1].plot(d.n_labeled, d.gap_to_random_raw_pts, "o-", ms=4, label=f"{s}: model only")
            ax[1].plot(d.n_labeled, d.gap_to_random_cs_pts, "s--", ms=4, label=f"{s}: after C&S")
    for x_ in ax:
        x_.axhline(0, color="k", lw=1); x_.set_xscale("log"); x_.set_xlabel("labeled nodes"); x_.grid(alpha=0.3); x_.legend(fontsize=6, ncol=2)
    ax[0].set_ylabel("accuracy points"); ax[0].set_title("Gain from Correct & Smooth", fontsize=10)
    ax[1].set_ylabel("gain over random (points)"); ax[1].set_title("Active learning gain, without and with C&S", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "cs.png"), dpi=160); plt.close(fig)
    print(t.round(3).to_string(index=False))
    return t


# --------------------------------------------------------------------------- shift study
def scope_main(argv=None):
    """Shift study. One results file holds the same grid under several pseudo-label settings (configurations,
    named with --names in order of appearance). Reports accuracy per setting and the paired difference to the
    first (reference) setting, plus the gain of each strategy over random within each setting."""
    p = argparse.ArgumentParser()
    p.add_argument("results_csv")
    p.add_argument("--names", required=True, help="comma list naming the configurations in order of appearance")
    p.add_argument("--outdir", default="results/figures")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = pd.read_csv(a.results_csv)
    cfgs = list(dict.fromkeys(df.cfg))
    names = a.names.split(",")
    if len(names) != len(cfgs):
        raise SystemExit(f"{len(cfgs)} configurations in the file but {len(names)} names given")
    df["setting"] = df.cfg.map(dict(zip(cfgs, names)))
    ref = names[0]
    rows = []
    for (s, n), d in df[df.ssl == "pseudo"].groupby(["strategy", "n_labeled"]):
        piv = d.pivot_table(index="seed", columns="setting", values="acc")
        none = df[(df.ssl == "none") & (df.strategy == s) & (df.n_labeled == n) & (df.setting == ref)].set_index("seed").acc
        for st_ in names:
            if st_ not in piv:
                continue
            dv = (piv[st_] - piv[ref]).dropna().values
            dn = (piv[st_] - none).dropna().values
            lo, hi = t_ci_(dn)
            rows.append(dict(strategy=s, n_labeled=n, setting=st_, acc=piv[st_].mean(), diff_vs_reference_pts=100 * dv.mean(),
                             gain_over_no_pseudo_pts=100 * dn.mean(), gain_lo=100 * lo, gain_hi=100 * hi, n_seeds=len(dn)))
    t = pd.DataFrame(rows)
    t["dataset"] = df.dataset.iloc[0]
    t.to_csv(os.path.join(a.outdir, "scope.csv"), index=False)
    S = sorted(t.strategy.unique())
    fig, ax = plt.subplots(1, len(S), figsize=(4.6 * len(S), 4), squeeze=False)
    for k, s in enumerate(S):
        for st_ in names:
            d = t[(t.strategy == s) & (t.setting == st_)]
            ax[0, k].plot(d.n_labeled, d.gain_over_no_pseudo_pts, "o-", ms=4, label=st_)
        ax[0, k].axhline(0, color="k", lw=1); ax[0, k].set_xscale("log"); ax[0, k].grid(alpha=0.3)
        ax[0, k].set_title(f"{s}: gain from pseudo-labels (points)", fontsize=10); ax[0, k].set_xlabel("labeled nodes")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "shift_study.png"), dpi=160); plt.close(fig)
    print(t[t.n_labeled == t.n_labeled.max()].round(3).to_string(index=False))
    return t


if __name__ == "__main__":
    import sys
    cmds = {"profile": profile_main, "setdiag": setdiag_main, "ssl": ssl_main, "curvefit": curvefit_main, "robust": robust_main, "transfer": transfer_main, "cs": cs_main, "scope": scope_main}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit("usage: python -m src.deep {" + "|".join(cmds) + "} [options]")
    cmds[sys.argv[1]](sys.argv[2:])
