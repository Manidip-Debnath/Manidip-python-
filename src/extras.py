"""Extra analyses: the 4-condition ablation (RQ3) and per-class / per-degree accuracy."""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import load_dataset
from .learners import TrainCfg, make_learner
from .run import parse_budgets


# --------------------------------------------------------------------------- ablation (RQ3)
def ablation_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("results_csv")
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--al_strategy", default="auto", help="'auto' = best mean accuracy among strategies run with and without ssl")
    p.add_argument("--budget_ranks", default="1,-2", help="which budgets to show, as ranks in the sorted list")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = pd.read_csv(a.results_csv)
    if "pseudo" not in set(df.ssl):
        print("no pseudo-label runs in the results; skipping the ablation")
        return None
    both = [s for s in df.strategy.unique() if s != "random" and {"none", "pseudo"} <= set(df[df.strategy == s].ssl)]
    if "random" not in set(df.strategy) or not both:
        print("need random and at least one other strategy run with and without pseudo-labels; skipping")
        return None
    al = a.al_strategy
    if al == "auto":
        al = df[(df.ssl == "none") & df.strategy.isin(both)].groupby("strategy").acc.mean().idxmax()
    budgets = sorted(df.n_labeled.unique())
    chosen = sorted({budgets[int(r)] for r in a.budget_ranks.split(",")})
    conds = [("neither", "random", "none"), ("SSL only", "random", "pseudo"), (f"AL only ({al})", al, "none"),
             (f"both ({al} + SSL)", al, "pseudo")]
    rows = []
    for n in chosen:
        for name, strat, ssl in conds:
            v = df[(df.strategy == strat) & (df.ssl == ssl) & (df.n_labeled == n)].sort_values("seed")
            rows.append(dict(n_labeled=n, condition=name, acc_mean=v.acc.mean(), acc_std=v.acc.std(ddof=1) if len(v) > 1 else np.nan,
                             f1_mean=v.macro_f1.mean(), n_seeds=len(v)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.outdir, "ablation.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.2
    for j, (name, _, _) in enumerate(conds):
        d = out[out.condition == name]
        ax.bar(np.arange(len(chosen)) + (j - 1.5) * w, d.acc_mean, w, yerr=d.acc_std.fillna(0), capsize=3, label=name)
    ax.set_xticks(np.arange(len(chosen)))
    ax.set_xticklabels([f"{n} labels" for n in chosen])
    lo = out.acc_mean.min()
    ax.set_ylim(max(0, lo - 0.1), min(1, out.acc_mean.max() + 0.05))
    ax.set_ylabel("test accuracy (mean ± std over seeds)")
    ax.set_title("Ablation: active learning vs semi-supervised learning vs both")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "ablation.png"), dpi=160)
    plt.close(fig)
    print(f"active-learning strategy used in the ablation: {al}")
    print(out.round(4).to_string(index=False))
    return out


# --------------------------------------------------------------------------- per class / degree
def perclass_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--selected_dir", default="results/selected")
    p.add_argument("--model", default="sign")
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--strategies", default="random,entropy,margin")
    p.add_argument("--budget", default="0.05", help="fraction of nodes (<1) or absolute count")
    p.add_argument("--sel_seed", type=int, default=0)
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
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    n = parse_budgets(a.budget, g.num_nodes, len(g.pool_idx))[0]
    cfg = TrainCfg(a.hidden, a.dropout, a.lr, a.wd, a.epochs, a.min_steps, a.batch_size)
    learner = make_learner(a.model, g, cfg, device, a.hops)
    y = g.y.numpy()[g.test_idx]
    deg = np.asarray(g.adj.sum(1)).ravel()[g.test_idx]
    q = np.unique(np.quantile(deg, [0.25, 0.5, 0.75]))
    bucket = np.searchsorted(q, deg, side="left")
    names = ["lowest degree quarter", "second quarter", "third quarter", "highest degree quarter"][: len(q) + 1]

    pc, bd = [], []
    for s in a.strategies.split(","):
        bought = np.load(os.path.join(a.selected_dir, f"{g.name}_{a.model}_{s}_none_s{a.sel_seed}.npy"))[:n]
        learner.fit(bought, g.y.numpy()[bought], None, a.sel_seed * 1_000_003 + n)  # same recipe and seed as run.py
        pred, _ = learner.predict(g.test_idx, argmax_only=True)
        ok = pred == y
        for c in np.unique(y):
            pc.append(dict(strategy=s, cls=int(c), support=int((y == c).sum()), acc=float(ok[y == c].mean())))
        for b in range(len(names)):
            if (bucket == b).any():
                bd.append(dict(strategy=s, degree_bucket=names[b], support=int((bucket == b).sum()), acc=float(ok[bucket == b].mean())))
        print(f"  {s}: overall test accuracy {ok.mean():.4f} with {n} labels", flush=True)
    pc, bd = pd.DataFrame(pc), pd.DataFrame(bd)
    pc.to_csv(os.path.join(a.outdir, "per_class.csv"), index=False)
    bd.to_csv(os.path.join(a.outdir, "by_degree.csv"), index=False)

    order = pc[pc.strategy == pc.strategy.iloc[0]].sort_values("support", ascending=False).cls.values
    strats = list(pc.strategy.unique())
    M = np.array([[pc[(pc.strategy == s) & (pc.cls == c)].acc.values[0] for c in order] for s in strats])
    fig, ax = plt.subplots(2 if len(strats) > 1 else 1, 1, figsize=(max(7, 0.28 * len(order) + 3), 3 + 1.2 * len(strats)), squeeze=False)
    im = ax[0, 0].imshow(M, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax[0, 0].set_yticks(range(len(strats))); ax[0, 0].set_yticklabels(strats)
    ax[0, 0].set_xticks(range(len(order))); ax[0, 0].set_xticklabels(order, fontsize=6)
    ax[0, 0].set_title(f"Per-class test accuracy at {n} labels (classes sorted by test frequency)", fontsize=10)
    fig.colorbar(im, ax=ax[0, 0], fraction=0.02)
    if len(strats) > 1:
        D = M[1:] - M[0]
        m = max(0.05, np.abs(D).max())
        im2 = ax[1, 0].imshow(D, aspect="auto", vmin=-m, vmax=m, cmap="RdBu")
        ax[1, 0].set_yticks(range(len(strats) - 1)); ax[1, 0].set_yticklabels([f"{s} - {strats[0]}" for s in strats[1:]])
        ax[1, 0].set_xticks(range(len(order))); ax[1, 0].set_xticklabels(order, fontsize=6)
        ax[1, 0].set_xlabel("class id"); ax[1, 0].set_title("Accuracy difference vs first strategy (blue = better)", fontsize=10)
        fig.colorbar(im2, ax=ax[1, 0], fraction=0.02)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "per_class.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / len(strats)
    for j, s in enumerate(strats):
        d = bd[bd.strategy == s]
        ax.bar(np.arange(len(d)) + (j - (len(strats) - 1) / 2) * w, d.acc, w, label=s)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names[: len(d)], fontsize=8)
    ax.set_ylabel("test accuracy"); ax.set_title(f"Accuracy by node degree at {n} labels")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "by_degree.png"), dpi=160); plt.close(fig)
    return pc, bd


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ("ablation", "perclass"):
        {"ablation": ablation_main, "perclass": perclass_main}[sys.argv[1]](sys.argv[2:])
    else:
        perclass_main()
