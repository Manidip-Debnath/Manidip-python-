"""Unit and white-box tests for src/data.py: graph construction, features, oracle, shift tools."""
import numpy as np
import pytest
import torch

from src.data import (LabelOracle, centrality, domain_scores, label_ceiling, make_synthetic, make_synthetic_shift,
                      propagate_features)

pytestmark = pytest.mark.unit


def test_adjacency_is_symmetric_binary_without_self_loops(g):
    A = g.adj
    assert (A != A.T).nnz == 0
    assert A.diagonal().sum() == 0
    assert set(np.unique(A.data)) == {1.0}


def test_splits_are_disjoint_and_cover_all_nodes(g, g_shift):
    for G in (g, g_shift):
        allidx = np.concatenate([G.pool_idx, G.valid_idx, G.test_idx])
        assert len(np.unique(allidx)) == len(allidx) == G.num_nodes


def test_shift_split_sizes_follow_products(g_shift):
    n = g_shift.num_nodes
    assert len(g_shift.pool_idx) == int(0.08 * n)
    assert len(g_shift.valid_idx) == int(0.02 * n)


def test_propagated_features_shape_and_standardisation(g):
    X = propagate_features(g, 2)
    assert X.shape == (g.num_nodes, g.x.shape[1] * 3)
    assert torch.allclose(X.mean(0), torch.zeros(X.shape[1]), atol=1e-3)
    assert torch.allclose(X.std(0, unbiased=False), torch.ones(X.shape[1]), atol=1e-2)


def test_hop0_block_is_raw_features_without_standardisation(g):
    X = propagate_features(g, 1, standardize=False)
    assert torch.allclose(X[:, : g.x.shape[1]], g.x)


@pytest.mark.whitebox
def test_one_hop_block_equals_normalised_adjacency_times_x(g):
    import scipy.sparse as sp
    X = propagate_features(g, 1, standardize=False).numpy()
    A = g.adj + sp.eye(g.num_nodes)
    d = 1 / np.sqrt(np.asarray(A.sum(1)).ravel())
    ref = (sp.diags(d) @ A @ sp.diags(d)) @ g.x.numpy()
    assert np.allclose(X[:, g.x.shape[1]:], ref, atol=1e-4)


def test_centrality_degree_and_pagerank(g):
    c = centrality(g)
    assert np.allclose(c["degree"], np.asarray(g.adj.sum(1)).ravel())
    assert (c["pagerank"] >= 0).all()


class TestOracle:
    def test_returns_true_labels_and_counts(self, g):
        o = LabelOracle(g.y, g.pool_idx)
        q = g.pool_idx[:10]
        assert (o.query(q) == g.y.numpy()[q]).all()
        assert o.n_queried == 10

    def test_refuses_outside_pool(self, g):
        o = LabelOracle(g.y, g.pool_idx)
        with pytest.raises(AssertionError, match="outside the pool"):
            o.query(g.test_idx[:1])

    def test_refuses_repeat_purchase(self, g):
        o = LabelOracle(g.y, g.pool_idx)
        o.query(g.pool_idx[:3])
        with pytest.raises(AssertionError, match="already bought"):
            o.query(g.pool_idx[2:4])

    def test_refuses_duplicates_in_one_query(self, g):
        o = LabelOracle(g.y, g.pool_idx)
        with pytest.raises(AssertionError, match="duplicate"):
            o.query(np.array([g.pool_idx[0], g.pool_idx[0]]))

    @pytest.mark.whitebox
    def test_label_noise_rate_never_true_class_and_no_aliasing(self, g):
        y_before = g.y.clone()
        o = LabelOracle(g.y, g.pool_idx, noise=0.3, noise_seed=1)
        got = o.query(g.pool_idx)
        wrong = got != g.y.numpy()[g.pool_idx]
        n = len(g.pool_idx)
        assert abs(wrong.mean() - 0.3) < 4 * np.sqrt(0.3 * 0.7 / n)       # binomial tolerance
        assert torch.equal(g.y, y_before)                                     # evaluation labels untouched
        o2 = LabelOracle(g.y, g.pool_idx, noise=0.3, noise_seed=1)
        assert (o2.query(g.pool_idx) == got).all()                            # deterministic per seed

    def test_flipped_labels_are_valid_classes(self, g):
        got = LabelOracle(g.y, g.pool_idx, noise=1.0, noise_seed=0).query(g.pool_idx)
        assert got.min() >= 0 and got.max() < g.num_classes
        assert (got != g.y.numpy()[g.pool_idx]).all()


def test_label_ceiling(g):
    assert label_ceiling(g) == 1.0
    h = make_synthetic(n=600, num_classes=3, seed=1)
    y = h.y.numpy()
    h.pool_idx = np.flatnonzero(y != 2)[:100]          # class 2 never in the pool
    h.test_idx = np.setdiff1d(np.arange(600), h.pool_idx)
    assert label_ceiling(h) == pytest.approx(1 - (y[h.test_idx] == 2).mean())


@pytest.mark.statistical
def test_domain_classifier_finds_shift_only_when_there_is_one(g):
    _, auc_none = domain_scores(g)
    _, auc_shift = domain_scores(make_synthetic_shift(n=20000))
    assert abs(auc_none - 0.5) < 0.06, "random split must look unshifted"
    assert auc_shift > 0.62, "products-like split must look shifted"


def test_colab_data_folder_override(monkeypatch):
    import src.data as D
    seen = {}
    monkeypatch.setattr(D, "_load_planetoid", lambda name, root: seen.setdefault("root", root) and (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setenv("LEL_DATA_ROOT", "/content/data")
    with pytest.raises(RuntimeError):
        D.load_dataset("cora")
    assert seen["root"] == "/content/data"
    seen.clear()
    with pytest.raises(RuntimeError):
        D.load_dataset("cora", root="elsewhere")          # an explicit root always wins
    assert seen["root"] == "elsewhere"


def test_memory_warning_for_large_ogb_datasets(monkeypatch, capsys):
    import src.data as D
    monkeypatch.setattr(D, "total_ram_gb", lambda: 8.0)
    monkeypatch.setattr(D, "_load_ogb", lambda name, root: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError):
        D.load_dataset("ogbn-products")
    assert "may need up to about 11 GB" in capsys.readouterr().out


@pytest.mark.unit
def test_latex_escaping_and_signed_numbers():
    from src.latex import esc, macro_name, num, pretty_run
    assert esc("shift_margin 50%") == r"shift\_margin 50\%"
    assert num(-0.78, 2, True) == "$-0.78$" and num(0.5) == "0.50"
    assert macro_name("primary diff") == "resPrimaryDiff" and macro_name("cs gain random") == "resCsGainRandom"
    assert pretty_run("coreset+ssl") == "core-set + pseudo-labels"


def test_ogb_download_prompt_is_answered_automatically(monkeypatch, tmp_path):
    """ogb's (y/N) prompt for large downloads must never block or abort a notebook run (this happened on a real run)."""
    pytest.importorskip("ogb")
    import ogb.nodeproppred as onp
    import ogb.nodeproppred.dataset_pyg as ogb_pyg
    import src.data as D
    seen = {}

    class FakeDataset:
        def __init__(self, name, root):
            seen["answer"] = ogb_pyg.decide_download("http://127.0.0.1:9/products.zip")   # unreachable URL: size unknown
            raise RuntimeError("stop after the prompt")

    monkeypatch.setattr(onp, "PygNodePropPredDataset", FakeDataset)
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(AssertionError("must not ask")))
    with pytest.raises(RuntimeError, match="stop after the prompt"):
        D._load_ogb("ogbn-products", str(tmp_path))
    assert seen["answer"] is True
    assert ogb_pyg.decide_download is not D._auto_confirm_download, "the original function is restored afterwards"


class TestSharedDatasetAndFeatures:
    """A real run on a laptop ran out of memory because every step reloaded ogbn-products and kept its own copy of
    the features. Now one dataset and one feature set are shared."""

    def test_same_dataset_object_is_shared_between_steps(self):
        from src.data import load_dataset
        assert load_dataset("synthetic", synthetic_n=1500) is load_dataset("synthetic", synthetic_n=1500)

    def test_switching_dataset_releases_the_old_one(self):
        import src.data as D
        a = D.load_dataset("synthetic", synthetic_n=1500)
        D.cached_features(a, 2)
        b = D.load_dataset("synthetic", synthetic_n=1600)
        assert b is not a and all(v[0] is not a for v in D._FEATURES.values())

    def test_features_are_computed_once_and_hop0_is_a_view(self, monkeypatch):
        import src.data as D
        g = D.load_dataset("synthetic", synthetic_n=1500)
        D.cached_features(g, 2)
        calls = []
        monkeypatch.setattr(D, "propagate_features", lambda *a, **k: calls.append(1))
        X2 = D.cached_features(g, 2)
        X0 = D.cached_features(g, 0)
        assert calls == [], "no recomputation"
        assert torch.allclose(X0, propagate_features(g, 0)), "hop-0 block equals the 0-hop features"
        assert X0.data_ptr() == X2.data_ptr(), "returned as a view, not a copy"

    def test_cache_never_returns_features_of_a_different_graph(self):
        import src.data as D
        g1 = make_synthetic(n=800, seed=1)
        X1 = D.cached_features(g1, 2).clone()
        g2 = make_synthetic(n=800, seed=2)
        assert not torch.allclose(D.cached_features(g2, 2), X1)

    def test_profile_homophily_matches_the_direct_computation(self, g):
        from src.deep import _same_label_neighbours
        same, deg = _same_label_neighbours(g, rows_per_chunk=97)
        A = g.adj.tocoo()
        y = g.y.numpy()
        direct = np.bincount(A.row, weights=(y[A.row] == y[A.col]), minlength=g.num_nodes)
        assert np.allclose(same, direct) and (deg == np.asarray(g.adj.sum(1)).ravel()).all()

    def test_ogb_and_planetoid_datasets_are_shared_too(self, monkeypatch):
        """The real bug behind the ogbn-products MemoryError: OGB datasets bypassed the shared copy, so every notebook
        step loaded a new 2 GB graph while the previous step's graph and 3 GB of features were still in memory."""
        import src.data as D
        from src.data import make_synthetic
        calls = []
        monkeypatch.setattr(D, "_load_ogb", lambda name, root: calls.append(name) or make_synthetic(n=800))
        D.clear_caches()
        a = D.load_dataset("ogbn-arxiv", root="x")
        D.cached_features(a, 2)
        b = D.load_dataset("ogbn-arxiv", root="x")
        assert a is b and calls == ["ogbn-arxiv"]
        D.load_dataset("ogbn-products", root="x")          # a different dataset frees the old one and its features first
        assert calls == ["ogbn-arxiv", "ogbn-products"] and all(v[0] is not a for v in D._FEATURES.values())
        D.clear_caches()
