"""Correct & Smooth (Huang et al., ICLR 2021): training-free label propagation on top of any base model.

1. Correct: spread the base model's errors on labeled nodes over the graph and add them back (autoscaled).
2. Smooth: clamp labeled nodes to their true labels and spread the corrected predictions.

Only the bought labels are used (never pseudo-labels, validation or test labels). The two propagation
strengths are fixed, not tuned, because no validation labels are allowed in this project.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def normalized_adjacency(adj: sp.csr_matrix, device="cpu"):
    """S = D^-1/2 A D^-1/2 (no self loops) as a torch sparse CSR tensor.

    Built from one copy of the CSR arrays, normalised in place: the old version (diag @ A @ diag, then COO with
    int64 indices and coalesce) needed about 6 GB of temporaries on ogbn-products, enough to crash a 12 GB Colab."""
    deg = np.diff(adj.indptr).astype(np.float32) if np.all(adj.data == 1) else np.asarray(adj.sum(1)).ravel().astype(np.float32)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    vals = adj.data.astype(np.float32, copy=True)
    vals *= np.repeat(dinv, np.diff(adj.indptr))
    vals *= dinv[adj.indices]
    crow = torch.from_numpy(adj.indptr.astype(np.int64))
    col = torch.from_numpy(adj.indices.astype(np.int64))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # "sparse CSR support is in beta": CSR @ dense is stable
        S = torch.sparse_csr_tensor(crow, col, torch.from_numpy(vals), size=adj.shape, check_invariants=False)
    return S.to(device)


def _spread(S, X0, alpha, iters):
    X = X0.clone()
    for _ in range(iters):
        X = (1 - alpha) * X0 + alpha * torch.sparse.mm(S, X)
    return X


@torch.no_grad()
def correct_and_smooth(probs, labeled, labeled_y, S, alpha_correct=0.8, alpha_smooth=0.8, iters=15):
    """probs: [N, C] base-model probabilities for every node. Returns [N, C] refined scores (argmax = prediction)."""
    dev = S.device
    Z = torch.as_tensor(np.asarray(probs), dtype=torch.float32, device=dev)
    N, C = Z.shape
    L = torch.as_tensor(np.asarray(labeled), dtype=torch.long, device=dev)
    Y = torch.zeros(len(L), C, device=dev)
    Y[torch.arange(len(L), device=dev), torch.as_tensor(np.asarray(labeled_y), dtype=torch.long, device=dev)] = 1.0

    # correct
    E0 = torch.zeros(N, C, device=dev)
    E0[L] = Y - Z[L]
    E = _spread(S, E0, alpha_correct, iters)
    sigma = E0[L].abs().sum(1).mean()
    norm = E.abs().sum(1, keepdim=True)
    Zc = Z + torch.where(norm > 0, sigma * E / norm.clamp_min(1e-12), torch.zeros_like(E))
    Zc = Zc.clamp(0, 1)

    # smooth
    Zc[L] = Y
    return _spread(S, Zc, alpha_smooth, iters).cpu().numpy()
