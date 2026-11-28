"""Label selection strategies (active learning) for node classification.

Every strategy gets a SelectCtx and returns k node ids drawn from ctx.unl (the unlabeled
pool). Strategies only see model outputs, graph structure and node features, never labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

MODEL_FREE = {"random", "degree", "pagerank", "typiclust"}
NEEDS_FEATS = {"typiclust", "switch"}       # use propagated node features (no model)
NEEDS_DOMAIN = {"shift_margin"}             # use the pool-vs-test domain score
STRATEGIES = ["random", "entropy", "margin", "degree", "pagerank", "coreset", "badge", "balanced_entropy", "cluster_margin", "age", "bald",
              "typiclust", "switch", "shift_margin"]


@dataclass
class SelectCtx:
    unl: np.ndarray                  # unlabeled pool node ids
    labeled: np.ndarray              # already bought node ids
    rng: np.random.Generator
    predict: Callable                # predict(idx, emb=False) -> (probs, emb)
    scores: dict                     # {"degree": ..., "pagerank": ...} over all nodes
    device: str = "cpu"
    cand_size: int = 20000           # candidate subset for the expensive strategies
    mc: Callable = None              # mc(idx, T) -> (mean probs, mutual information) with dropout on
    feats: object = None             # propagated features (torch tensor), for model-free typicality
    num_classes: int = 0
    switch_per_class: float = 10.0


def _top(score, k, largest=True):
    k = min(k, len(score))
    s = -score if largest else score
    return np.argpartition(s, k - 1)[:k]


def _candidates(ctx: SelectCtx, k: int):
    m = min(len(ctx.unl), max(ctx.cand_size, 3 * k))
    return ctx.unl[ctx.rng.choice(len(ctx.unl), m, replace=False)]


def select_random(ctx, k):
    return ctx.unl[ctx.rng.choice(len(ctx.unl), k, replace=False)]


def select_entropy(ctx, k):
    p, _ = ctx.predict(ctx.unl)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    return ctx.unl[_top(ent, k)]


def select_margin(ctx, k):
    p, _ = ctx.predict(ctx.unl)
    top2 = np.partition(p, -2, axis=1)[:, -2:]
    return ctx.unl[_top(top2[:, 1] - top2[:, 0], k, largest=False)]


def _select_static(name):
    def f(ctx, k):
        return ctx.unl[_top(ctx.scores[name][ctx.unl], k)]
    return f


def select_coreset(ctx, k):
    """k-center greedy on penultimate-layer embeddings, over a random candidate subset."""
    cand = _candidates(ctx, k)
    k = min(k, len(cand))
    _, Ec = ctx.predict(cand, emb=True)
    _, El = ctx.predict(ctx.labeled, emb=True)
    Ec = torch.from_numpy(Ec).to(ctx.device)
    mind = torch.full((len(cand),), float("inf"), device=ctx.device)
    for i in range(0, len(El), 4096):
        d = torch.cdist(Ec, torch.from_numpy(El[i:i + 4096]).to(ctx.device))
        mind = torch.minimum(mind, d.min(1).values)
    chosen = []
    for _ in range(k):
        j = int(torch.argmax(mind))
        chosen.append(j)
        mind = torch.minimum(mind, (Ec - Ec[j]).pow(2).sum(1).sqrt())
        mind[j] = -1.0
    return cand[np.array(chosen)]


def select_badge(ctx, k):
    """BADGE: k-means++ seeding on gradient embeddings g = (p - onehot(yhat)) x h.

    Inner products factorise, <g_i, g_j> = <a_i, a_j><h_i, h_j>, so the C*H dimensional
    gradient embeddings are never materialised.
    """
    cand = _candidates(ctx, k)
    k = min(k, len(cand))
    P, H = ctx.predict(cand, emb=True)
    A = P.copy()
    A[np.arange(len(P)), P.argmax(1)] -= 1.0
    a, h = torch.from_numpy(A).to(ctx.device), torch.from_numpy(H).to(ctx.device)
    g2 = (a ** 2).sum(1) * (h ** 2).sum(1)
    gen = torch.Generator(device=ctx.device).manual_seed(int(ctx.rng.integers(2 ** 31 - 1)))

    def dist2(j):
        return (g2 + g2[j] - 2 * (a @ a[j]) * (h @ h[j])).clamp_min(0)

    j = int(torch.argmax(g2))
    chosen, d2 = [j], dist2(j)
    d2[j] = 0
    for _ in range(k - 1):
        s = d2.sum()
        if float(s) <= 1e-12:  # all remaining points coincide with a chosen centre
            free = torch.ones(len(cand), dtype=torch.bool, device=ctx.device)
            free[torch.tensor(chosen, device=ctx.device)] = False
            j = int(torch.nonzero(free)[0])
        else:
            j = int(torch.multinomial(d2 / s, 1, generator=gen))
        chosen.append(j)
        d2 = torch.minimum(d2, dist2(j))
        d2[j] = 0
    return cand[np.array(chosen)]


def select_bald(ctx, k):
    """BALD (Houlsby et al. 2011, Gal et al. 2017): mutual information between the prediction and the model
    parameters, estimated with MC-dropout. Unlike softmax entropy it separates 'the model is unsure because the
    classes overlap' (high entropy in every pass, low BALD) from 'the passes disagree' (high BALD)."""
    _, mi = ctx.mc(ctx.unl)
    return ctx.unl[_top(mi, k)]


def select_typiclust(ctx, k):
    """TypiClust (Hacohen et al. 2022, simplified): cluster labeled + candidate nodes into |L| + k clusters on
    propagated features, then from the clusters with the fewest labels (largest first) buy the most TYPICAL node
    (highest inverse mean distance to its nearest neighbours in the cluster). Model-free, meant for tiny budgets."""
    from sklearn.cluster import MiniBatchKMeans

    cand = _candidates(ctx, k)
    k = min(k, len(cand))
    lab = ctx.labeled if len(ctx.labeled) <= 5000 else ctx.rng.choice(ctx.labeled, 5000, replace=False)
    Xc = ctx.feats[torch.from_numpy(np.asarray(cand))].numpy()
    Xl = ctx.feats[torch.from_numpy(np.asarray(lab))].numpy()
    K = int(max(2, min(len(lab) + k, len(cand) // 5)))
    km = MiniBatchKMeans(K, n_init=1, batch_size=4096, random_state=int(ctx.rng.integers(2 ** 31 - 1))).fit(np.vstack([Xc, Xl]))
    cc, cl = km.labels_[:len(cand)], km.labels_[len(cand):]
    lab_count, size = np.bincount(cl, minlength=K), np.bincount(cc, minlength=K)
    typ = np.zeros(len(cand))
    members = {}
    for c in np.unique(cc):
        m = np.flatnonzero(cc == c)
        if len(m) > 1:
            x = torch.from_numpy(Xc[m])
            D = torch.cdist(x, x).numpy()
            kk = min(20, len(m) - 1)
            nn = np.partition(D, kk, axis=1)[:, 1:kk + 1]
            typ[m] = 1.0 / (nn.mean(1) + 1e-8)
        members[c] = list(m[np.argsort(-typ[m], kind="stable")])
    order = [c for c in np.lexsort((-size, lab_count)) if c in members]
    chosen = []
    while len(chosen) < k:
        progress = False
        for c in order:
            if members[c]:
                chosen.append(members[c].pop(0))
                progress = True
                if len(chosen) == k:
                    break
        if not progress:
            break
    return cand[np.array(chosen)]


def select_switch(ctx, k):
    """Budget-aware switch: typical nodes (TypiClust) while there are fewer than `switch_per_class` labels per
    class, margin sampling afterwards (the 'opposite strategies for low and high budgets' hypothesis)."""
    if len(ctx.labeled) < ctx.switch_per_class * max(ctx.num_classes, 1):
        return select_typiclust(ctx, k)
    return select_margin(ctx, k)


def select_shift_margin(ctx, k):
    """Margin sampling weighted toward pool nodes that look like the TEST distribution.
    Weight = odds that the node is a test node, from a features-only pool-vs-test classifier (clipped)."""
    p, _ = ctx.predict(ctx.unl)
    s = ctx.scores["test_likeness"][ctx.unl].astype(np.float64)
    w = np.clip(s / np.clip(1 - s, 1e-6, None), 0.05, 20.0)
    return ctx.unl[_top((1.0 - _margin(p)) * w, k)]


def _margin(p):
    top2 = np.partition(p, -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def select_balanced_entropy(ctx, k):
    """Entropy sampling with an equal share per predicted class (round robin).

    Plain entropy sampling can starve classes the model is confident about, and with 47 imbalanced
    classes it tends to buy many near-duplicates from the same confusing class pair. Here the most
    uncertain node of every predicted class is taken first, then the second most uncertain, and so on.
    """
    p, _ = ctx.predict(ctx.unl)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    pred = p.argmax(1)
    rank = np.empty(len(ent), np.int64)
    for c in np.unique(pred):
        m = np.flatnonzero(pred == c)
        rank[m[np.argsort(-ent[m], kind="stable")]] = np.arange(len(m))
    order = np.lexsort((-ent, rank))  # primary key: rank within class, secondary: higher entropy first
    return ctx.unl[order[:k]]


def select_cluster_margin(ctx, k):
    """Uncertainty plus diversity (after Cluster-Margin, Citovsky et al. 2021, simplified).

    Take the lowest-margin nodes among the unlabeled pool, cluster their embeddings, then buy round robin
    across clusters (smallest clusters first), most uncertain node of each cluster first.
    """
    from sklearn.cluster import MiniBatchKMeans

    p, _ = ctx.predict(ctx.unl)
    m = min(len(ctx.unl), max(ctx.cand_size, 3 * k))
    pick = np.argpartition(_margin(p), m - 1)[:m] if m < len(ctx.unl) else np.arange(len(ctx.unl))
    cand = ctx.unl[pick]
    mar = _margin(p[pick])
    _, E = ctx.predict(cand, emb=True)
    nc = int(max(2, min(k, len(cand) // 4)))
    lab = MiniBatchKMeans(nc, n_init=1, batch_size=4096, random_state=int(ctx.rng.integers(2 ** 31 - 1))).fit_predict(E)
    size = np.bincount(lab, minlength=nc)
    rank = np.empty(len(cand), np.int64)
    for c in np.unique(lab):
        mm = np.flatnonzero(lab == c)
        rank[mm[np.argsort(mar[mm], kind="stable")]] = np.arange(len(mm))
    order = np.lexsort((mar, size[lab], rank))
    return cand[order[:k]]


def _pct(v):
    """Percentile rank in [0, 1]."""
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r / max(len(v) - 1, 1)


def select_age(ctx, k):
    """AGE (Cai et al. 2017): percentile of entropy, density and PageRank, with weights that move from
    structure (density, PageRank) early to uncertainty later as labels accumulate."""
    from sklearn.cluster import MiniBatchKMeans

    cand = _candidates(ctx, k)
    P, E = ctx.predict(cand, emb=True)
    ent = -(P * np.log(P + 1e-12)).sum(1)
    nc = int(min(P.shape[1], max(2, len(cand) // 20)))
    km = MiniBatchKMeans(nc, n_init=1, batch_size=4096, random_state=int(ctx.rng.integers(2 ** 31 - 1))).fit(E)
    dens = 1.0 / (1.0 + np.linalg.norm(E - km.cluster_centers_[km.labels_], axis=1))
    t = len(ctx.labeled) / max(k, 1)
    gamma = float(np.clip(0.9 ** t, 0.05, 0.95))       # weight on the structural terms shrinks over time
    alpha = 1.0 - gamma                                 # weight on entropy grows
    score = alpha * _pct(ent) + gamma / 2 * _pct(dens) + gamma / 2 * _pct(ctx.scores["pagerank"][cand])
    return cand[_top(score, k)]


REGISTRY = {
    "random": select_random, "entropy": select_entropy, "margin": select_margin,
    "degree": _select_static("degree"), "pagerank": _select_static("pagerank"),
    "coreset": select_coreset, "badge": select_badge,
    "balanced_entropy": select_balanced_entropy, "cluster_margin": select_cluster_margin, "age": select_age,
    "bald": select_bald, "typiclust": select_typiclust, "switch": select_switch, "shift_margin": select_shift_margin,
}


def select_nodes(name: str, ctx: SelectCtx, k: int) -> np.ndarray:
    out = REGISTRY[name](ctx, k)
    assert len(out) == k and len(np.unique(out)) == k, f"{name} returned a bad selection"
    return np.asarray(out)
