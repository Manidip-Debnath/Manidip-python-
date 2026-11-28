"""Active / semi-supervised label-efficiency experiments.

For each (seed, strategy, ssl) the loop is:
  1. buy an initial random set (identical for every strategy within a seed),
  2. train, evaluate on the held-out test nodes, log one CSV row,
  3. ask the strategy for the next batch, buy it from the oracle, retrain, repeat
     until the largest budget is reached.

Budgets < 1 are fractions of ALL nodes (0.005 = 0.5%); budgets >= 1 are absolute counts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
import zlib

import numpy as np
import torch
from sklearn.metrics import f1_score

from .cs import correct_and_smooth, normalized_adjacency
from .data import LabelOracle, cached_features, centrality, domain_scores, label_ceiling, load_dataset
from .learners import TrainCfg, make_learner
from .select import MODEL_FREE, NEEDS_DOMAIN, NEEDS_FEATS, SelectCtx, select_nodes
from .pseudo import pseudo_labels

FIELDS = ["dataset", "model", "strategy", "ssl", "seed", "n_labeled", "frac_of_nodes", "pool_frac", "acc", "macro_f1",
          "acc_cs", "f1_cs", "train_time", "select_time", "pl_count", "pl_acc", "n_queried", "cfg"]
CFG_KEYS = ["model", "hops", "fanouts", "hidden", "dropout", "lr", "wd", "epochs", "min_steps", "batch_size",
            "ssl_thr", "ssl_ratio", "ssl_weight", "max_batch", "cand_size", "eval_subsample", "label_noise",
            "ssl_scope", "ssl_mode", "cs", "cs_alpha", "switch_per_class"]


def cfg_hash(args):
    """Short hash of everything that changes results, so a resumed run never mixes settings silently."""
    return hashlib.md5("|".join(f"{k}={getattr(args, k)}" for k in CFG_KEYS).encode()).hexdigest()[:8]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--model", default="sign", choices=["sign", "sage"])
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--fanouts", default="10,10")
    p.add_argument("--budgets", default="500,1000,2000,5000,10000,20000",
                   help="comma list: 0.01 = fraction of ALL nodes, p0.01 = fraction of the label POOL, 500 = absolute count")
    p.add_argument("--strategies", default="random,entropy,margin,coreset,degree,pagerank")
    p.add_argument("--ssl", default="none", help="comma list from: none, pseudo")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--max_batch", type=int, default=5000, help="max labels bought per selection step")
    p.add_argument("--cand_size", type=int, default=20000)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--min_steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--ssl_thr", type=float, default=0.9)
    p.add_argument("--ssl_ratio", type=float, default=2.0)
    p.add_argument("--ssl_weight", type=float, default=1.0)
    p.add_argument("--ssl_scope", default="pool", choices=["pool", "all"],
                   help="where pseudo-labels may come from: the unlabeled pool only, or every unlabeled node (transductive)")
    p.add_argument("--ssl_mode", default="balanced", choices=["balanced", "threshold"],
                   help="balanced: every class gets pseudo-labels in proportion to its real labels (default); threshold: global confidence cut")
    p.add_argument("--cs", action="store_true", help="also report accuracy after Correct & Smooth post-processing")
    p.add_argument("--cs_alpha", type=float, default=0.8)
    p.add_argument("--switch_per_class", type=float, default=10.0, help="'switch' strategy: typical nodes until this many labels per class")
    p.add_argument("--label_noise", type=float, default=0.0, help="probability that a bought label is wrong (robustness test)")
    p.add_argument("--eval_subsample", type=int, default=0, help="0 = evaluate on the full test set")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--selected_dir", default="results/selected")
    return p.parse_args(argv)


def parse_budgets(spec, n_nodes, pool_size):
    def one(b):
        b = b.strip()
        if b.startswith("p"):
            return int(round(float(b[1:]) * pool_size))
        return int(round(float(b) * n_nodes)) if float(b) < 1 else int(float(b))
    asked = sorted({one(b) for b in str(spec).split(",")})
    out = [b for b in asked if 0 < b <= pool_size]
    dropped = [b for b in asked if b not in out]
    if dropped:
        print(f"WARNING: budgets {dropped} were dropped (zero or larger than the label pool of {pool_size}).", flush=True)
    assert out, "no valid budgets"
    if out[-1] > 0.3 * pool_size:
        print(f"WARNING: the largest budget ({out[-1]}) is {out[-1] / pool_size:.0%} of the label pool ({pool_size}). "
              "Selection freedom shrinks as the budget approaches the pool, so every strategy converges to the same set "
              "and differences between strategies are compressed by construction. Prefer budgets below ~30% of the pool.", flush=True)
    return out


def evaluate(learner, g, test_idx):
    pred, _ = learner.predict(test_idx, argmax_only=True)
    y = g.y.numpy()[test_idx]
    return float((pred == y).mean()), float(f1_score(y, pred, average="macro"))


def archive_if_outdated(path):
    """A results file from an older version has different columns. Move it aside (never delete it) and start fresh."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        header = f.readline().strip().split(",")
    if header != FIELDS:
        new = f"{path}.old-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            os.replace(path, new)
        except PermissionError:
            raise SystemExit(f"{path} is from an older version and is open in another program (Excel?). Close it and run again.")
        print(f"NOTE: {path} was written by an older version of this code (different columns). "
              f"It was moved to {new} and a fresh file is started.", flush=True)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    import pandas as pd
    df = pd.read_csv(path)
    return set(zip(df.dataset, df.model, df.strategy, df.ssl, df.seed, df.n_labeled, df.cfg))


def run_one(g, learner, scores, strategy, ssl, seed, budgets, args, device, test_idx, writer, fh, S=None, feats=None):
    C = g.num_classes
    oracle = LabelOracle(g.y, g.pool_idx, args.label_noise, seed)
    unl_mask = np.zeros(g.num_nodes, bool)
    unl_mask[g.pool_idx] = True
    budget_set = set(budgets)

    init = np.random.default_rng(10_000 + seed).choice(g.pool_idx, budgets[0], replace=False)
    labeled, labeled_y = init.copy(), oracle.query(init)
    unl_mask[init] = False
    # The generator depends on the strategy and seed only (NOT on ssl): random selection then buys the same
    # nodes with and without pseudo-labels, so the effect of semi-supervised learning is measured on paired sets.
    sel_rng = np.random.default_rng(zlib.crc32(strategy.encode()) + 7919 * seed)

    acc_train = acc_sel = 0.0

    def train():
        nonlocal acc_train
        t0 = time.time()
        ts = seed * 1_000_003 + len(labeled)
        learner.fit(labeled, labeled_y, None, ts)
        pl_n, pl_acc = 0, float("nan")
        if ssl == "pseudo":
            if args.ssl_scope == "all":  # transductive: any node without a bought label (features only, never its label)
                m_all = np.ones(g.num_nodes, bool)
                m_all[labeled] = False
                unl = np.flatnonzero(m_all)
            else:
                unl = np.flatnonzero(unl_mask)
            probs, _ = learner.predict(unl)
            pl_idx, pl_y = pseudo_labels(probs, unl, labeled_y, C, args.ssl_thr, args.ssl_ratio, args.ssl_mode)
            pl_n = len(pl_idx)
            if pl_n:
                pl_acc = float((g.y.numpy()[pl_idx] == pl_y).mean())  # diagnostic only, never used in training
                idx = np.concatenate([labeled, pl_idx])
                yy = np.concatenate([labeled_y, pl_y])
                w = np.concatenate([np.ones(len(labeled)), np.full(pl_n, args.ssl_weight)])
                learner.fit(idx, yy, w, ts + 1)
        acc_train += time.time() - t0
        return pl_n, pl_acc

    def log(pl_n, pl_acc):
        nonlocal acc_train, acc_sel
        assert oracle.n_queried == len(labeled), "label count mismatch"
        acc, f1 = evaluate(learner, g, test_idx)
        acc_cs = f1_cs = float("nan")
        if S is not None:
            P_all, _ = learner.predict(np.arange(g.num_nodes))
            H = correct_and_smooth(P_all, labeled, labeled_y, S, args.cs_alpha, args.cs_alpha)
            yt, pt = g.y.numpy()[test_idx], H[test_idx].argmax(1)
            acc_cs, f1_cs = float((pt == yt).mean()), float(f1_score(yt, pt, average="macro"))
        row = dict(dataset=g.name, model=args.model, strategy=strategy, ssl=ssl, seed=seed,
                   n_labeled=len(labeled), frac_of_nodes=len(labeled) / g.num_nodes, pool_frac=len(labeled) / len(g.pool_idx), acc=acc, macro_f1=f1, acc_cs=acc_cs, f1_cs=f1_cs,
                   train_time=acc_train, select_time=acc_sel, pl_count=pl_n, pl_acc=pl_acc, n_queried=oracle.n_queried,
                   cfg=args.cfg)
        writer.writerow(row)
        fh.flush()
        print(f"  [{g.name}/{args.model}] seed={seed} {strategy:8s} ssl={ssl:6s} n={len(labeled):7d} "
              f"acc={acc:.4f} f1={f1:.4f} train={acc_train:6.1f}s sel={acc_sel:6.1f}s pl={pl_n}", flush=True)
        acc_train = acc_sel = 0.0

    pl = train()
    log(*pl)
    while len(labeled) < budgets[-1]:
        target = min(b for b in budgets if b > len(labeled))
        k = min(args.max_batch, target - len(labeled))
        t0 = time.time()
        ctx = SelectCtx(unl=np.flatnonzero(unl_mask), labeled=labeled, rng=sel_rng,
                        predict=learner.predict, scores=scores, device=device, cand_size=args.cand_size,
                        mc=learner.predict_mc, feats=feats, num_classes=C, switch_per_class=args.switch_per_class)
        new = select_nodes(strategy, ctx, k)
        acc_sel += time.time() - t0
        assert unl_mask[new].all(), "strategy picked a node outside the unlabeled pool"
        labeled_y = np.concatenate([labeled_y, oracle.query(new)])
        labeled = np.concatenate([labeled, new])
        unl_mask[new] = False
        if strategy not in MODEL_FREE or len(labeled) in budget_set:
            pl = train()
        if len(labeled) in budget_set:
            log(*pl)

    os.makedirs(args.selected_dir, exist_ok=True)
    np.save(os.path.join(args.selected_dir, f"{g.name}_{args.model}_{strategy}_{ssl}_s{seed}.npy"), labeled)


def main(argv=None):
    args = parse_args(argv)
    args.cfg = cfg_hash(args)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    print(f"device={device}", flush=True)
    g = load_dataset(args.dataset, args.root, args.synthetic_n)
    budgets = parse_budgets(args.budgets, g.num_nodes, len(g.pool_idx))
    print(f"{g.name}: N={g.num_nodes} pool={len(g.pool_idx)} test={len(g.test_idx)} classes={g.num_classes} "
          f"budgets={budgets}", flush=True)
    ceil = label_ceiling(g)
    if ceil < 0.999:
        print(f"WARNING: {1 - ceil:.1%} of test nodes belong to classes with no node in the label pool; "
              f"no method can exceed {ceil:.1%} test accuracy.", flush=True)
    test_idx = g.test_idx
    if args.eval_subsample and args.eval_subsample < len(test_idx):
        test_idx = np.sort(np.random.default_rng(123).choice(test_idx, args.eval_subsample, replace=False))
    cfg = TrainCfg(args.hidden, args.dropout, args.lr, args.wd, args.epochs, args.min_steps, args.batch_size)
    learner = make_learner(args.model, g, cfg, device, args.hops, tuple(int(f) for f in args.fanouts.split(",")))
    scores = centrality(g)
    strategies = args.strategies.split(",")
    feats = None
    if set(strategies) & (NEEDS_FEATS | NEEDS_DOMAIN):
        feats = cached_features(g, 2)
    if set(strategies) & NEEDS_DOMAIN:
        scores["test_likeness"], auc = domain_scores(g, feats)
        print(f"pool-vs-test domain classifier AUC = {auc:.3f} (0.5 = no shift)", flush=True)
    S = normalized_adjacency(g.adj, device) if args.cs else None

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    archive_if_outdated(args.out)
    finished = done_keys(args.out)
    new_file = not os.path.exists(args.out)
    seeds = [int(s) for s in args.seeds.split(",")]
    todo = [(sd, st, ss) for sd in seeds for st in strategies for ss in args.ssl.split(",")]
    left = [k for k in todo if (g.name, args.model, k[1], k[2], k[0], budgets[-1], args.cfg) not in finished]
    print(f"{len(todo) - len(left)} of {len(todo)} runs already done; {len(left)} to go", flush=True)
    t0, n_done = time.time(), 0
    with open(args.out, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for seed, strategy, ssl in todo:
            if (g.name, args.model, strategy, ssl, seed, budgets[-1], args.cfg) in finished:
                continue
            run_one(g, learner, scores, strategy, ssl, seed, budgets, args, device, test_idx, writer, fh, S, feats)
            n_done += 1
            el = time.time() - t0
            print(f"PROGRESS {n_done}/{len(left)} runs | elapsed {_hms(el)} | about {_hms(el / n_done * (len(left) - n_done))} left "
                  "(rough; strategies differ in cost)", flush=True)


def _hms(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


if __name__ == "__main__":
    main()
