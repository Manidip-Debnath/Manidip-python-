"""Pseudo-labeling and Correct & Smooth: property-based unit tests and exact white-box cases."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.cs import correct_and_smooth, normalized_adjacency
from src.pseudo import pseudo_labels


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(1, 120), st.just(4)), elements=st.floats(0.01, 1)),
       st.lists(st.integers(0, 3), min_size=1, max_size=30), st.floats(0.2, 0.95), st.floats(0.5, 4))
def test_pseudo_labels_respect_threshold_and_caps(raw, labeled_y, thr, ratio):
    probs = raw / raw.sum(1, keepdims=True)
    unl = np.arange(1000, 1000 + len(probs))
    ly = np.array(labeled_y)
    idx, py = pseudo_labels(probs, unl, ly, 4, thr, ratio)
    counts = np.bincount(ly, minlength=4)
    assert np.isin(idx, unl).all() and len(np.unique(idx)) == len(idx)
    loc = idx - 1000
    assert (probs[loc].max(1) >= thr - 1e-12).all()
    assert (py == probs[loc].argmax(1)).all()
    got = np.bincount(py, minlength=4)
    assert (got <= np.floor(ratio * counts)).all()
    assert (got[counts == 0] == 0).all()


@pytest.mark.whitebox
def test_pseudo_labels_keep_the_most_confident_when_capped():
    probs = np.array([[0.95, 0.05], [0.99, 0.01], [0.91, 0.09], [0.10, 0.90]])
    idx, py = pseudo_labels(probs, np.arange(4), np.array([0]), 2, thr=0.9, ratio=1)
    assert list(idx) == [1] and list(py) == [0]


@pytest.mark.whitebox
def test_balanced_mode_prevents_the_rich_get_richer_collapse():
    """Class 2 is never predicted confidently. A global threshold gives it no pseudo-labels (so the retrained model
    forgets it); the balanced mode still gives it its share, from its own most confident nodes."""
    rng = np.random.default_rng(0)
    conf = np.r_[np.full(30, 0.95), np.full(30, 0.95), np.full(30, 0.55)]
    cls = np.r_[np.zeros(30, int), np.ones(30, int), np.full(30, 2)]
    probs = np.full((90, 3), 0.0)
    probs[np.arange(90), cls] = conf
    for i in range(90):
        others = [c for c in range(3) if c != cls[i]]
        probs[i, others] = (1 - conf[i]) / 2
    labeled_y = np.r_[np.zeros(5, int), np.ones(5, int), np.full(5, 2)]
    _, thr_y = pseudo_labels(probs, np.arange(90), labeled_y, 3, thr=0.9, ratio=2, mode="threshold")
    _, bal_y = pseudo_labels(probs, np.arange(90), labeled_y, 3, thr=0.9, ratio=2, mode="balanced")
    assert np.bincount(thr_y, minlength=3)[2] == 0
    assert list(np.bincount(bal_y, minlength=3)) == [10, 10, 10]


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(1, 120), st.just(4)), elements=st.floats(0.01, 1)),
       st.lists(st.integers(0, 3), min_size=1, max_size=30), st.floats(0.5, 4))
def test_balanced_mode_gives_each_class_exactly_its_cap_when_possible(raw, labeled_y, ratio):
    probs = raw / raw.sum(1, keepdims=True)
    ly = np.array(labeled_y)
    idx, py = pseudo_labels(probs, np.arange(len(probs)), ly, 4, 0.99, ratio, mode="balanced")
    pred = probs.argmax(1)
    counts = np.bincount(ly, minlength=4)
    want = np.minimum(np.floor(ratio * counts), np.bincount(pred, minlength=4)) * (counts > 0)
    assert (np.bincount(py, minlength=4) == want).all()


def _two_cliques(n=6):
    A = np.zeros((2 * n, 2 * n))
    A[:n, :n] = 1
    A[n:, n:] = 1
    np.fill_diagonal(A, 0)
    return sp.csr_matrix(A.astype(np.float32))


@pytest.mark.whitebox
def test_normalized_adjacency_is_symmetric_with_spectral_radius_at_most_one():
    A = _two_cliques()
    S = normalized_adjacency(A).to_dense().numpy()
    assert np.allclose(S, S.T)
    assert np.abs(np.linalg.eigvalsh(S)).max() <= 1 + 1e-5


@pytest.mark.whitebox
def test_cs_recovers_cluster_labels_from_one_label_each_and_useless_base_model():
    A = _two_cliques(6)
    S = normalized_adjacency(A)
    probs = np.full((12, 2), 0.5)
    H = correct_and_smooth(probs, np.array([0, 6]), np.array([0, 1]), S)
    assert (H.argmax(1) == np.r_[np.zeros(6), np.ones(6)]).all()


@pytest.mark.whitebox
def test_cs_keeps_labeled_nodes_and_does_nothing_without_edges():
    S = normalized_adjacency(sp.csr_matrix((5, 5), dtype=np.float32))
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(3), 5)
    H = correct_and_smooth(probs, np.array([0]), np.array([2]), S)
    assert H[0].argmax() == 2
    assert (H[1:].argmax(1) == probs[1:].argmax(1)).all()
