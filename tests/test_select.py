"""Unit, white-box and property-based tests for every selection strategy."""
import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from src.data import centrality, propagate_features
from src.select import REGISTRY, SelectCtx, _pct, _top, select_nodes

ALL = sorted(REGISTRY)


def make_ctx(g, learner, lab, seed=0, predict=None, **kw):
    unl = np.setdiff1d(g.pool_idx, lab)
    scores = centrality(g)
    scores["test_likeness"] = np.full(g.num_nodes, 0.5, np.float32)
    return SelectCtx(unl=unl, labeled=lab, rng=np.random.default_rng(seed), predict=predict or learner.predict,
                     scores=scores, cand_size=300, mc=learner.predict_mc, feats=propagate_features(g, 2),
                     num_classes=g.num_classes, **kw)


@pytest.mark.unit
@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("k", [1, 25])
def test_every_strategy_returns_k_unique_unlabeled_pool_nodes(g, trained, name, k):
    learner, lab = trained
    ctx = make_ctx(g, learner, lab)
    out = select_nodes(name, ctx, k)
    assert len(out) == k and len(np.unique(out)) == k
    assert np.isin(out, ctx.unl).all() and not np.isin(out, lab).any()


@pytest.mark.unit
@pytest.mark.parametrize("name", ALL)
def test_every_strategy_is_deterministic_given_the_seed(g, trained, name):
    learner, lab = trained
    a = select_nodes(name, make_ctx(g, learner, lab, seed=3), 20)
    b = select_nodes(name, make_ctx(g, learner, lab, seed=3), 20)
    assert (np.sort(a) == np.sort(b)).all()


@pytest.mark.whitebox
def test_entropy_and_margin_pick_the_most_uncertain(g, trained):
    learner, lab = trained
    ctx = make_ctx(g, learner, lab)
    p, _ = learner.predict(ctx.unl)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    top2 = np.sort(p, 1)[:, -2:]
    mar = top2[:, 1] - top2[:, 0]
    assert set(select_nodes("entropy", ctx, 15)) == set(ctx.unl[np.argsort(-ent)[:15]])
    assert set(select_nodes("margin", ctx, 15)) == set(ctx.unl[np.argsort(mar)[:15]])


@pytest.mark.whitebox
def test_balanced_entropy_is_round_robin_over_predicted_classes(g, trained):
    learner, lab = trained
    ctx = make_ctx(g, learner, lab)
    pred = learner.predict(ctx.unl)[0].argmax(1)
    avail = np.bincount(pred, minlength=g.num_classes)
    k = 3 * int((avail > 0).sum())
    out = select_nodes("balanced_entropy", ctx, k)
    got = np.bincount(learner.predict(out)[0].argmax(1), minlength=g.num_classes)
    full = avail >= 3
    assert (got[full] == 3).all(), "each class with enough candidates gets exactly its share"


@pytest.mark.whitebox
def test_coreset_first_pick_is_the_farthest_candidate(g, trained, monkeypatch):
    import src.select as S
    learner, lab = trained
    ctx = make_ctx(g, learner, lab)
    cand_holder = {}
    orig = S._candidates

    def spy(c, k):
        cand_holder["c"] = orig(c, k)
        return cand_holder["c"]
    monkeypatch.setattr(S, "_candidates", spy)
    first = select_nodes("coreset", ctx, 1)[0]
    cand = cand_holder["c"]
    _, Ec = learner.predict(cand, emb=True)
    _, El = learner.predict(lab, emb=True)
    d = torch.cdist(torch.from_numpy(Ec), torch.from_numpy(El)).min(1).values.numpy()
    assert first == cand[d.argmax()]


@pytest.mark.whitebox
def test_degree_strategy_buys_highest_degree(g, trained):
    learner, lab = trained
    ctx = make_ctx(g, learner, lab)
    deg = ctx.scores["degree"][ctx.unl]
    out = select_nodes("degree", ctx, 10)
    assert ctx.scores["degree"][out].min() >= np.sort(deg)[-10]


@pytest.mark.whitebox
def test_typiclust_is_model_free(g, trained):
    learner, lab = trained

    def forbidden(*a, **k):
        raise RuntimeError("typiclust must not call the model")
    out = select_nodes("typiclust", make_ctx(g, learner, lab, predict=forbidden), 10)
    assert len(out) == 10


@pytest.mark.whitebox
def test_switch_uses_typicality_then_margin(g, trained):
    learner, lab = trained
    called = {"n": 0}

    def counting(*a, **k):
        called["n"] += 1
        return learner.predict(*a, **k)
    select_nodes("switch", make_ctx(g, learner, lab, predict=counting, switch_per_class=1000), 5)
    assert called["n"] == 0, "below the threshold the switch must not use the model"
    select_nodes("switch", make_ctx(g, learner, lab, predict=counting, switch_per_class=1), 5)
    assert called["n"] > 0, "above the threshold it must use margin sampling"


@pytest.mark.whitebox
def test_shift_margin_equals_margin_when_there_is_no_shift(g, trained):
    learner, lab = trained
    assert set(select_nodes("shift_margin", make_ctx(g, learner, lab), 12)) == set(select_nodes("margin", make_ctx(g, learner, lab), 12))


@pytest.mark.whitebox
def test_mc_dropout_outputs_and_leaves_model_in_eval_mode(g, trained):
    learner, lab = trained
    p, mi = learner.predict_mc(g.test_idx[:200], T=6)
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    assert (mi >= -1e-5).all(), "mutual information is never negative"
    assert not learner.model.training
    a, _ = learner.predict(g.test_idx[:50])
    b, _ = learner.predict(g.test_idx[:50])
    assert np.array_equal(a, b), "ordinary predictions stay deterministic after MC-dropout"


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=200, unique=True), st.integers(1, 50))
def test_top_returns_the_k_largest(vals, k):
    v = np.array(vals)
    k = min(k, len(v))
    assert set(_top(v, k)) == set(np.argsort(-v)[:k])
    assert set(_top(v, k, largest=False)) == set(np.argsort(v)[:k])


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=2, max_size=200))
def test_percentile_rank_is_monotone_in_unit_interval(vals):
    v = np.array(vals)
    r = _pct(v)
    assert r.min() >= 0 and r.max() <= 1
    o = np.argsort(v, kind="stable")
    assert (np.diff(r[o]) >= 0).all()
