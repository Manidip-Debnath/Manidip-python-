"""Models behind one interface: fit(idx, y, weights, seed) and predict(idx, emb, argmax_only).

* SignLearner: MLP on precomputed propagated features [X, AX, A^2X]. hops=0 gives the
  plain MLP baseline. Cheap enough to run the whole experiment grid.
* SageLearner: 2-layer GraphSAGE (mean aggregator) with fixed-fanout neighbour sampling,
  written with plain numpy sampling so it needs no pyg-lib / torch-sparse.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import GraphData, cached_features, propagate_features


@dataclass
class TrainCfg:
    hidden: int = 256
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    min_steps: int = 500
    batch_size: int = 2048


# --------------------------------------------------------------------------- networks
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, return_emb=False):
        h = self.drop(F.relu(self.l1(x)))
        e = F.relu(self.l2(h))
        logits = self.out(self.drop(e))
        return (logits, e) if return_emb else logits


class SageNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.s1, self.n1 = nn.Linear(in_dim, hidden), nn.Linear(in_dim, hidden, bias=False)
        self.s2, self.n2 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, xs, xn1, xn2, return_emb=False):
        # xs [b,F]; xn1 [b,f1,F]; xn2 [b,f1,f2,F]
        h1_s = self.drop(F.relu(self.s1(xs) + self.n1(xn1.mean(1))))
        h1_n = self.drop(F.relu(self.s1(xn1) + self.n1(xn2.mean(2))))
        e = F.relu(self.s2(h1_s) + self.n2(h1_n.mean(1)))
        logits = self.out(self.drop(e))
        return (logits, e) if return_emb else logits


# --------------------------------------------------------------------------- learners
class BaseLearner:
    predict_chunk = 16384

    def __init__(self, num_classes: int, cfg: TrainCfg, device: str):
        self.C, self.cfg, self.device = num_classes, cfg, device
        self.model = None

    def _build(self):
        raise NotImplementedError

    def _inputs(self, nodes: np.ndarray, rng) -> tuple:
        raise NotImplementedError

    def fit(self, idx, y, weights=None, seed: int = 0):
        cfg = self.cfg
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.model = self._build().to(self.device).train()
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        idx = np.asarray(idx)
        n = len(idx)
        bs = min(cfg.batch_size, n)
        steps = max(cfg.min_steps, cfg.epochs * math.ceil(n / bs))
        y_t = torch.as_tensor(np.asarray(y), dtype=torch.long, device=self.device)
        w_t = None if weights is None else torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=self.device)
        order, ptr = rng.permutation(n), 0
        for _ in range(steps):
            if ptr + bs > n:
                order, ptr = rng.permutation(n), 0
            b = order[ptr:ptr + bs]
            ptr += bs
            logits = self.model(*self._inputs(idx[b], rng))
            bt = torch.as_tensor(b, device=self.device)
            loss = F.cross_entropy(logits, y_t[bt], reduction="none")
            loss = loss.mean() if w_t is None else (loss * w_t[bt]).sum() / w_t[bt].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def predict(self, idx, emb: bool = False, argmax_only: bool = False):
        """Returns (probs or argmax, embeddings or None) as numpy arrays."""
        self.model.eval()
        idx = np.asarray(idx)
        rng = np.random.default_rng(0)  # fixed, so repeated predictions agree
        P, E = [], []
        for i in range(0, len(idx), self.predict_chunk):
            logits, e = self.model(*self._inputs(idx[i:i + self.predict_chunk], rng), return_emb=True)
            P.append(logits.argmax(1).cpu().numpy() if argmax_only else F.softmax(logits, 1).cpu().numpy())
            if emb:
                E.append(e.cpu().numpy())
        P = np.concatenate(P) if P else np.zeros((0,) if argmax_only else (0, self.C))
        return P, (np.concatenate(E) if emb and E else None)


    @torch.no_grad()
    def predict_mc(self, idx, T: int = 8, seed: int = 0):
        """MC-dropout: T stochastic forward passes with dropout on.
        Returns (mean probabilities [n, C], mutual information [n]) where MI = H[mean p] - mean H[p_t] (the BALD score)."""
        idx = np.asarray(idx)
        devices = [torch.device(self.device).index or 0] if str(self.device).startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):   # dropout masks from a local seed: reproducible, global RNG untouched
            torch.manual_seed(10_007 + seed)
            return self._predict_mc(idx, T, seed)

    def _predict_mc(self, idx, T, seed):
        self.model.train()
        try:
            mean_p, mean_h = [], []
            for i in range(0, len(idx), self.predict_chunk):
                chunk = idx[i:i + self.predict_chunk]
                ps = []
                for t in range(T):
                    rng = np.random.default_rng(seed * 1000 + t)
                    logits, _ = self.model(*self._inputs(chunk, rng), return_emb=True)
                    ps.append(F.softmax(logits, 1))
                ps = torch.stack(ps)                                        # T x b x C
                mp = ps.mean(0)
                mean_p.append(mp.cpu().numpy())
                ent_of_mean = -(mp * torch.log(mp + 1e-12)).sum(1)
                mean_ent = -(ps * torch.log(ps + 1e-12)).sum(2).mean(0)
                mean_h.append((ent_of_mean - mean_ent).cpu().numpy())
        finally:
            self.model.eval()
        if not mean_p:
            return np.zeros((0, self.C)), np.zeros(0)
        return np.concatenate(mean_p), np.concatenate(mean_h)


class SignLearner(BaseLearner):
    def __init__(self, X: torch.Tensor, num_classes, cfg, device):
        super().__init__(num_classes, cfg, device)
        self.X = X

    def _build(self):
        return MLP(self.X.shape[1], self.cfg.hidden, self.C, self.cfg.dropout)

    def _inputs(self, nodes, rng):
        return (self.X[torch.from_numpy(nodes)].to(self.device),)


class SageLearner(BaseLearner):
    predict_chunk = 4096

    def __init__(self, X: torch.Tensor, adj, num_classes, cfg, device, fanouts=(10, 10)):
        super().__init__(num_classes, cfg, device)
        self.X, self.f1, self.f2 = X, fanouts[0], fanouts[1]
        self.indptr, self.indices = adj.indptr.astype(np.int64), adj.indices.astype(np.int64)

    def _build(self):
        return SageNet(self.X.shape[1], self.cfg.hidden, self.C, self.cfg.dropout)

    def _sample(self, nodes, f, rng):
        """f neighbours per node, with replacement; isolated nodes use themselves."""
        start = self.indptr[nodes]
        deg = self.indptr[nodes + 1] - start
        offs = (rng.random((len(nodes), f)) * np.maximum(deg, 1)[:, None]).astype(np.int64)
        nb = self.indices[np.minimum(start[:, None] + offs, len(self.indices) - 1)]
        return np.where((deg > 0)[:, None], nb, nodes[:, None])

    def _inputs(self, nodes, rng):
        b = len(nodes)
        n1 = self._sample(nodes, self.f1, rng)
        n2 = self._sample(n1.reshape(-1), self.f2, rng)
        X = self.X
        xs = X[torch.from_numpy(nodes)]
        xn1 = X[torch.from_numpy(n1)]
        xn2 = X[torch.from_numpy(n2)].view(b, self.f1, self.f2, -1)
        return xs.to(self.device), xn1.to(self.device), xn2.to(self.device)


def make_learner(model: str, g: GraphData, cfg: TrainCfg, device: str, hops: int = 2, fanouts=(10, 10)):
    if model == "sign":
        return SignLearner(cached_features(g, hops), g.num_classes, cfg, device)
    if model == "sage":
        return SageLearner(cached_features(g, 0), g.adj, g.num_classes, cfg, device, fanouts)
    raise ValueError(model)
