"""Datasets, propagated features, graph centrality and the label oracle.

Supported datasets: ogbn-products, ogbn-arxiv (OGB), cora / citeseer / pubmed
(Planetoid, for quick tests) and "synthetic" (a class-imbalanced homophilous
random graph for scale and speed tests).
"""
from __future__ import annotations

from dataclasses import dataclass

import os

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class GraphData:
    name: str
    x: torch.Tensor            # N x F float32 raw node features
    y: torch.Tensor            # N long labels (only the oracle and evaluation touch these)
    adj: sp.csr_matrix         # symmetric, binary, no self loops
    pool_idx: np.ndarray       # nodes whose labels may be bought (OGB train split)
    valid_idx: np.ndarray
    test_idx: np.ndarray       # final evaluation only
    num_classes: int

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])


# --------------------------------------------------------------------------- loading
def _adjacency(row, col, n, symmetrize):
    A = sp.coo_matrix((np.ones(len(row), np.float32), (row, col)), shape=(n, n)).tocsr()
    if symmetrize:
        A = A + A.T
    d = A.diagonal()
    if d.any():
        A = A - sp.diags(d)
    A.eliminate_zeros()
    A.sum_duplicates()
    A.data[:] = 1.0
    return A.tocsr().astype(np.float32, copy=False)


def _auto_confirm_download(url):
    """ogb asks 'This will download X GB. Will you proceed? (y/N)' for files over 1 GB (ogbn-products). In a notebook
    that prompt is easy to miss, any answer but 'y' aborts, and ogb then calls exit(), which fails as a confusing
    NameError. Choosing the dataset already means we want it, so answer yes and say how big the download is."""
    try:
        import urllib.request
        size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers.get("Content-Length", 0)) / 2 ** 30
        print(f"Downloading {url.rsplit('/', 1)[-1]} ({size:.2f} GB); this happens once.", flush=True)
    except Exception:
        print(f"Downloading {url.rsplit('/', 1)[-1]}; this happens once.", flush=True)
    return True


def _load_ogb(name, root):
    import ogb.nodeproppred.dataset_pyg as ogb_pyg
    from ogb.nodeproppred import PygNodePropPredDataset

    # ogb calls torch.load without weights_only=False, which newer torch versions reject.
    orig = torch.load

    def _patched(*a, **k):
        k.setdefault("weights_only", False)
        return orig(*a, **k)

    torch.load = _patched
    orig_decide = ogb_pyg.decide_download
    ogb_pyg.decide_download = _auto_confirm_download
    try:
        ds = PygNodePropPredDataset(name=name, root=root)
    finally:
        torch.load = orig
        ogb_pyg.decide_download = orig_decide
    data = ds[0]
    split = {k: v.numpy().copy() for k, v in ds.get_idx_split().items()}
    n = int(data.num_nodes)
    x, y = data.x.float().contiguous(), data.y.view(-1).long().clone()
    ei = data.edge_index
    del ds, data   # drop the PyG copies before building the adjacency (ogbn-products: about 3 GB)
    # Build the adjacency with int32 indices (half the memory of int64); ogbn-products has 124M directed edges.
    row = ei[0].numpy().astype(np.int32)
    col = ei[1].numpy().astype(np.int32)
    del ei
    import gc
    gc.collect()
    # ogbn-products is already stored symmetric; ogbn-arxiv is directed (citations).
    adj = _adjacency(row, col, n, symmetrize=(name != "ogbn-products"))
    del row, col
    gc.collect()
    return GraphData(name, x, y, adj, split["train"], split["valid"], split["test"], int(y.max()) + 1)


def _load_planetoid(name, root):
    from torch_geometric.datasets import Planetoid

    ds = Planetoid(root, name={"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[name])
    d = ds[0]
    ei = d.edge_index.numpy()
    n = int(d.num_nodes)
    adj = _adjacency(ei[0], ei[1], n, symmetrize=True)
    test = np.flatnonzero(d.test_mask.numpy())
    val = np.flatnonzero(d.val_mask.numpy())
    pool = np.setdiff1d(np.arange(n), test)  # every non-test node can be bought
    return GraphData(name, d.x.float(), d.y.long(), adj, pool, val, test, int(d.y.max()) + 1)


def make_synthetic(n=50000, num_classes=10, feat_dim=64, avg_deg=10, homophily=0.7, signal=0.6, seed=0):
    rng = np.random.default_rng(seed)
    prior = rng.dirichlet(np.ones(num_classes) * 2.0)
    y = rng.choice(num_classes, size=n, p=prior)
    centers = rng.normal(size=(num_classes, feat_dim)).astype(np.float32)
    x = (signal * centers[y] + rng.normal(size=(n, feat_dim))).astype(np.float32)
    m = n * avg_deg // 2
    src = rng.integers(0, n, m)
    order = np.argsort(y, kind="stable")
    counts = np.bincount(y, minlength=num_classes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    cls = y[src]
    pick = starts[cls] + (rng.random(m) * counts[cls]).astype(np.int64)
    dst = np.where(rng.random(m) < homophily, order[pick], rng.integers(0, n, m))
    adj = _adjacency(src, dst, n, symmetrize=True)
    perm = rng.permutation(n)
    n_test, n_val = int(0.5 * n), int(0.05 * n)
    return GraphData("synthetic", torch.from_numpy(x), torch.from_numpy(y).long(), adj,
                     np.sort(perm[n_test + n_val:]), np.sort(perm[n_test:n_test + n_val]),
                     np.sort(perm[:n_test]), num_classes)


def make_synthetic_shift(n=50000, num_classes=10, feat_dim=64, avg_deg=10, homophily=0.5, signal=0.25, seed=0,
                         pool_share=0.08, valid_share=0.02, class_shift=0.3):
    """Synthetic graph with an ogbn-products-like split: nodes are ranked by a latent 'popularity'
    (degree plus a class effect plus noise); the most popular 8% form the label pool, the next 2% validation,
    and the long tail (90%) the test set. Pool and test then differ in degree, class prior and features,
    which is the setting the shift-aware methods are meant for."""
    g = make_synthetic(n, num_classes, feat_dim, avg_deg, homophily, signal, seed)
    rng = np.random.default_rng(seed + 1)
    y = g.y.numpy()
    deg = np.asarray(g.adj.sum(1)).ravel()
    class_effect = rng.normal(0, class_shift, num_classes)  # 1.0 made whole classes vanish from the pool
    pop = np.log1p(deg) + class_effect[y] + rng.normal(0, 0.5, n)
    order = np.argsort(-pop, kind="stable")
    n_pool, n_val = int(pool_share * n), int(valid_share * n)
    g.name = "synthetic_shift"
    g.pool_idx = np.sort(order[:n_pool])
    g.valid_idx = np.sort(order[n_pool:n_pool + n_val])
    g.test_idx = np.sort(order[n_pool + n_val:])
    return g


NEEDS_RAM_GB = {"ogbn-products": 11, "ogbn-arxiv": 3}  # rough peak estimates (scaled from a quarter-size measurement, Nov 2026)


def total_ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):   # Windows has no sysconf
        try:
            import psutil
            return psutil.virtual_memory().total / 1e9
        except ImportError:
            return None


_LAST = {"key": None, "g": None}
_FEATURES: dict = {}


def clear_caches():
    """Release the shared dataset and its features (e.g. before loading a different large dataset)."""
    import gc
    _LAST["key"], _LAST["g"] = None, None
    _FEATURES.clear()
    gc.collect()


def cached_features(g, hops: int):
    """Propagated features, computed once per graph and shared by every step.

    Only one graph's features are kept: on ogbn-products each copy is about 3 GB, and keeping one per step
    (the old behaviour) ran a 16 GB laptop out of memory. The hop-0 block of the 2-hop features is identical to
    the 0-hop features (same per-column standardisation), so it is returned as a view instead of a new array.
    Each entry also holds a reference to its graph, so a recycled object id can never return stale features."""
    entry = _FEATURES.get((id(g), hops))
    if entry is not None and entry[0] is g:
        return entry[1]
    if hops == 0:
        e2 = _FEATURES.get((id(g), 2))
        if e2 is not None and e2[0] is g:
            return e2[1][:, : g.x.shape[1]]
    for k in [k for k, v in _FEATURES.items() if v[0] is not g]:
        del _FEATURES[k]
    X = propagate_features(g, hops)
    _FEATURES[(id(g), hops)] = (g, X)
    return X


def load_dataset(name, root="data", synthetic_n=50000):
    """Load a dataset once and share it: every notebook step asks for the same dataset, and reloading
    ogbn-products in each step (about 2 GB per copy) multiplied memory use."""
    if root == "data":   # Colab: datasets on the fast local disk, results on Google Drive (set by the notebook)
        root = os.environ.get("LEL_DATA_ROOT", root)
    name = name.lower()
    synthetic = not (name.startswith("ogbn-") or name in ("cora", "citeseer", "pubmed"))
    key = (name, os.path.abspath(root), int(synthetic_n) if synthetic else 0)
    if _LAST["key"] == key:
        return _LAST["g"]
    clear_caches()  # free the previous dataset (and its features) BEFORE loading another one
    if name.startswith("ogbn-"):
        need, have = NEEDS_RAM_GB.get(name), total_ram_gb()
        if need and have and have < need:
            print(f"WARNING: {name} may need up to about {need} GB of RAM at peak and this machine has {have:.1f} GB. If the kernel "
                  "crashes while loading, use a High-RAM Colab runtime or a lab machine, or run MODE = 'arxiv' (fits a laptop).", flush=True)
        g = _load_ogb(name, root)
    elif name in ("cora", "citeseer", "pubmed"):
        g = _load_planetoid(name, root)
    else:
        g = _load_uncached(name, root, synthetic_n)
    _LAST["key"], _LAST["g"] = key, g
    return g


def _load_uncached(name, root, synthetic_n):
    if name == "synthetic":
        return make_synthetic(n=synthetic_n)
    if name == "synthetic_shift":
        return make_synthetic_shift(n=synthetic_n)
    raise ValueError(f"unknown dataset {name}")


# --------------------------------------------------------------------------- features
def _standardize_inplace(X):
    n = X.shape[0]
    s = np.zeros(X.shape[1], np.float64)
    s2 = np.zeros(X.shape[1], np.float64)
    for i in range(0, n, 50_000):     # small float64 chunks: constant extra memory (about 0.2 GB) at any graph size
        c = X[i:i + 50_000].astype(np.float64)
        s += c.sum(0)
        s2 += (c * c).sum(0)
    mu = s / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0)) + 1e-6
    X -= mu.astype(np.float32)
    X /= sd.astype(np.float32)


def propagate_features(g: GraphData, hops: int, standardize: bool = True) -> torch.Tensor:
    """SIGN-style features [X, AX, A^2 X, ...] with A = D^-1/2 (A+I) D^-1/2.

    Uses only node features and graph structure (no labels), so computing it once
    for the whole graph is transductive but leak-free.
    """
    n = g.num_nodes
    x = g.x.numpy().astype(np.float32, copy=False)
    f = x.shape[1]
    X = np.empty((n, f * (hops + 1)), np.float32)
    X[:, :f] = x
    if hops > 0:
        # Normalise one copy of A+I in place (D^-1/2 (A+I) D^-1/2) instead of D @ A @ D, which creates two more
        # full-size temporaries; on ogbn-products (124M non-zeros) that saves several GB of peak memory.
        An = (g.adj + sp.eye(n, dtype=np.float32, format="csr")).tocsr()
        An.data = An.data.astype(np.float32, copy=False)
        dinv = (1.0 / np.sqrt(np.asarray(An.sum(1)).ravel())).astype(np.float32)
        An.data *= np.repeat(dinv, np.diff(An.indptr))
        An.data *= dinv[An.indices]
        cur = x
        for k in range(1, hops + 1):
            cur = np.asarray(An @ cur, dtype=np.float32)
            X[:, k * f:(k + 1) * f] = cur
        del An, cur, dinv   # release the normalised adjacency (about 1 GB on ogbn-products) before standardising
    if standardize:
        _standardize_inplace(X)
    return torch.from_numpy(X)


def centrality(g: GraphData, iters: int = 30, damping: float = 0.85):
    A = g.adj
    n = g.num_nodes
    deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
    inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    r = np.full(n, 1.0 / n, np.float32)
    for _ in range(iters):
        r = ((1 - damping) / n + damping * (A @ (r * inv))).astype(np.float32)
    return {"degree": deg, "pagerank": r}


def label_ceiling(g: GraphData) -> float:
    """Highest test accuracy any method trained on pool labels can reach: the share of test nodes whose class
    occurs at least once in the label pool (a class absent from the pool can never be predicted correctly)."""
    y = g.y.numpy()
    present = np.bincount(y[g.pool_idx], minlength=g.num_classes) > 0
    return float(present[y[g.test_idx]].mean())


def domain_scores(g: GraphData, X=None, sample: int = 20000, seed: int = 0):
    """Probability that a node 'looks like' the test set, from a logistic regression that separates pool
    nodes from test nodes using features only (split membership is public; no labels are used).

    Returns (score for every node, held-out AUC of the pool-vs-test classifier)."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    X = propagate_features(g, 2) if X is None else X
    Xn = X.numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    rng = np.random.default_rng(seed)
    m = min(sample, len(g.pool_idx), len(g.test_idx))
    P, T = rng.choice(g.pool_idx, m, replace=False), rng.choice(g.test_idx, m, replace=False)
    idx = np.r_[P, T]
    lab = np.r_[np.zeros(m), np.ones(m)]
    perm = rng.permutation(2 * m)
    tr, te = perm[: m], perm[m:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=300, C=0.1).fit(Xn[idx[tr]], lab[tr])
    auc = float(roc_auc_score(lab[te], clf.predict_proba(Xn[idx[te]])[:, 1]))
    s = np.empty(g.num_nodes, np.float32)
    for i in range(0, g.num_nodes, 200_000):
        s[i:i + 200_000] = clf.predict_proba(Xn[i:i + 200_000])[:, 1]
    return s, auc


# --------------------------------------------------------------------------- oracle
class LabelOracle:
    """The only path through which training labels are obtained.

    It refuses nodes outside the pool and nodes that were already bought, and it
    counts queries, so every method provably trains on exactly its label budget.
    """

    def __init__(self, y: torch.Tensor, pool_idx: np.ndarray, noise: float = 0.0, noise_seed: int = 0):
        """noise > 0 simulates an unreliable annotator: each pool label is replaced, once and for good, by a
        different random class with that probability. Evaluation always uses the clean labels."""
        self._y = y.numpy().copy()
        if noise > 0:
            rng = np.random.default_rng(777_000 + noise_seed)
            C = int(self._y.max()) + 1
            flip = np.zeros(len(self._y), bool)
            flip[pool_idx] = rng.random(len(pool_idx)) < noise
            self._y[flip] = (self._y[flip] + rng.integers(1, C, flip.sum())) % C  # never the true class
        self.in_pool = np.zeros(len(self._y), bool)
        self.in_pool[pool_idx] = True
        self.queried = np.zeros(len(self._y), bool)

    @property
    def n_queried(self) -> int:
        return int(self.queried.sum())

    def query(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        assert len(np.unique(idx)) == len(idx), "duplicate nodes in one query"
        assert self.in_pool[idx].all(), "label requested outside the pool (leakage)"
        assert not self.queried[idx].any(), "label already bought"
        self.queried[idx] = True
        return self._y[idx].copy()
