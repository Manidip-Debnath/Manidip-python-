"""White-box tests of the explainability code: sampled computation graphs, evaluation protocols,
occlusion, and the completeness axiom of integrated gradients."""
import numpy as np
import pytest
import torch

from src.data import propagate_features
from src.explain import (ExplainGCN, _chance_jaccard, _eval, _probs, _probs_masked, gradient_scores, occlusion_scores,
                         ranking_metrics, sample_subgraph)

pytestmark = pytest.mark.whitebox


@pytest.fixture(scope="module")
def setup(g):
    X = propagate_features(g, 0)
    ip, ix = g.adj.indptr.astype(np.int64), g.adj.indices.astype(np.int64)
    v = int(g.test_idx[np.argmax(np.diff(ip)[g.test_idx])])  # a well-connected test node
    nd, ei, pos = sample_subgraph(ip, ix, [v], (6, 4), np.random.default_rng(0))
    torch.manual_seed(0)
    model = ExplainGCN(X.shape[1], 16, g.num_classes).eval()
    return g, nd, ei, int(pos[0]), X[torch.from_numpy(nd)], v


def test_sampled_edges_are_real_edges_pointing_to_the_explained_side(setup):
    g, nd, ei, c, x, v = setup
    src, dst = nd[ei[0].numpy()], nd[ei[1].numpy()]
    assert all(g.adj[s, d] == 1 for s, d in zip(src, dst))
    assert nd[c] == v
    assert (dst == v).any()
    assert ei.max() < len(nd)


def test_mask_protocol_with_all_ones_equals_unmasked_model(setup):
    g, nd, ei, c, x, v = setup
    E = ei.shape[1]
    m = setup_model(setup)
    assert np.allclose(_probs_masked(m, x, ei, c, np.ones(E, bool)), _probs(m, x, ei, c), atol=1e-6)


def setup_model(setup):
    torch.manual_seed(0)
    g = setup[0]
    return ExplainGCN(setup[4].shape[1], 16, g.num_classes).eval()


def test_masks_are_cleared_after_use(setup):
    g, nd, ei, c, x, v = setup
    m = setup_model(setup)
    before = _probs(m, x, ei, c)
    _probs_masked(m, x, ei, c, np.zeros(ei.shape[1], bool))
    assert np.allclose(_probs(m, x, ei, c), before)


def test_remove_and_mask_protocols_differ_when_edges_are_dropped(setup):
    g, nd, ei, c, x, v = setup
    m = setup_model(setup)
    keep = np.zeros(ei.shape[1], bool)
    keep[: ei.shape[1] // 3] = True
    assert not np.allclose(_eval(m, x, ei, c, keep, "remove"), _eval(m, x, ei, c, keep, "mask"))


@pytest.mark.parametrize("protocol", ["remove", "mask"])
def test_occlusion_matches_manual_single_edge_removal(setup, protocol):
    g, nd, ei, c, x, v = setup
    m = setup_model(setup)
    occ = occlusion_scores(m, x, ei, c, protocol)
    p0 = _probs(m, x, ei, c)
    keep = np.ones(ei.shape[1], bool)
    keep[3] = False
    assert occ[3] == pytest.approx(p0[p0.argmax()] - _eval(m, x, ei, c, keep, protocol)[p0.argmax()], abs=1e-6)


def test_keeping_every_edge_never_changes_the_prediction(setup):
    g, nd, ei, c, x, v = setup
    m = setup_model(setup)
    E = ei.shape[1]
    for proto in ("remove", "mask"):
        r = ranking_metrics(m, x, ei, c, np.arange(E), E, proto)
        assert r["keep"] == 1


def test_integrated_gradients_completeness(setup):
    """Sum of IG attributions = f(all weights 1) - f(all weights 0) for the predicted-class logit."""
    g, nd, ei, c, x, v = setup
    m = setup_model(setup)
    E = ei.shape[1]
    with torch.no_grad():
        pred = int(m(x, ei)[c].argmax())
        f1 = float(m(x, ei, torch.ones(E))[c, pred])
        f0 = float(m(x, ei, torch.zeros(E))[c, pred])
    ig = gradient_scores(m, x, ei, c, steps=128)
    assert ig.sum() == pytest.approx(f1 - f0, rel=0.03, abs=1e-3)


@pytest.mark.statistical
def test_chance_jaccard_matches_simulation():
    rng = np.random.default_rng(0)
    k, E = 5, 40
    a = [rng.choice(E, k, replace=False) for _ in range(20000)]
    b = [rng.choice(E, k, replace=False) for _ in range(20000)]
    sim = np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)])
    assert abs(_chance_jaccard(k, E) - sim) < 0.01
