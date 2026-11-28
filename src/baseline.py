"""Gate 1 check: train on ALL pool labels (the official OGB training set) and report accuracy.

Expected for ogbn-products (published OGB numbers, approximate): MLP low 60s %, GraphSAGE and
SIGN-style models high 70s to low 80s %. If your numbers are more than ~2 points below the
published ones, fix the pipeline before running any experiment.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from .data import load_dataset
from .learners import TrainCfg, make_learner


# Test accuracy on ogbn-products from the OGB leaderboard (https://ogb.stanford.edu/docs/leader_nodeprop/, checked Oct 2026)
PUBLISHED = {"ogbn-products": {"mlp": 0.6106, "sage": 0.7870, "sign": 0.8052},
             # Hu et al. 2020 (OGB), Table 6; SIGN has no official ogbn-arxiv entry
             "ogbn-arxiv": {"mlp": 0.5550, "sage": 0.7149}}
TOLERANCE = 0.02


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--models", default="mlp,sign,sage", help="mlp = SIGN with 0 hops")
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--fanouts", default="10,10")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/baselines.csv")
    a = p.parse_args(argv)
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    cfg = TrainCfg(epochs=a.epochs, batch_size=a.batch_size, min_steps=500)
    pool_y = g.y.numpy()[g.pool_idx]
    rows = []
    for m in a.models.split(","):
        learner = make_learner("sign" if m in ("mlp", "sign") else "sage", g, cfg, device,
                               0 if m == "mlp" else a.hops, tuple(int(f) for f in a.fanouts.split(",")))
        t0 = time.time()
        learner.fit(g.pool_idx, pool_y, None, 0)
        fit_t = time.time() - t0
        res = {"dataset": g.name, "model": m, "n_train": len(g.pool_idx), "fit_seconds": round(fit_t, 1)}
        for split, idx in (("valid", g.valid_idx), ("test", g.test_idx)):
            pred, _ = learner.predict(idx, argmax_only=True)
            y = g.y.numpy()[idx]
            if split == "valid" and np.intersect1d(idx, g.pool_idx).size:
                res["valid_acc"], res["valid_macro_f1"] = float("nan"), float("nan")  # leaked into the pool: meaningless
                continue
            res[f"{split}_acc"] = round(float((pred == y).mean()), 4)
            res[f"{split}_macro_f1"] = round(float(f1_score(y, pred, average="macro")), 4)
        ref = PUBLISHED.get(g.name, {}).get(m)
        if ref is not None:
            res["published_test_acc"], res["gap_to_published"] = ref, round(res["test_acc"] - ref, 4)
            res["gate1"] = "PASS" if res["test_acc"] >= ref - TOLERANCE else "FAIL"
        else:
            res["published_test_acc"], res["gap_to_published"], res["gate1"] = float("nan"), float("nan"), "no reference"
        print(res, flush=True)
        rows.append(res)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
