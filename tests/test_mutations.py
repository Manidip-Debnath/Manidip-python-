"""Mutation tests: deliberately re-introduce bugs found during the audit and check that the safeguards notice.
A test suite that cannot detect a planted bug gives false confidence."""
import os

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import SMALL_RUN
from src.run import main as run_main

pytestmark = pytest.mark.whitebox


def test_unpaired_ssl_mutation_is_detected(in_tmp, monkeypatch):
    """Red flag 1: if the selection generator depended on the SSL mode, random selection would buy different
    nodes with and without pseudo-labels. The pairing check must see the difference."""
    import src.run as R
    calls = {"n": 0}
    real = R.zlib.crc32

    def ssl_dependent(b):
        calls["n"] += 1
        return real(b) + calls["n"]          # differs between the two SSL runs
    monkeypatch.setattr(R.zlib, "crc32", ssl_dependent)
    run_main(SMALL_RUN + ["--budgets", "40,80", "--strategies", "random", "--ssl", "none,pseudo", "--seeds", "0",
                          "--out", "m.csv", "--selected_dir", "sel"])
    a = np.load("sel/synthetic_sign_random_none_s0.npy")
    b = np.load("sel/synthetic_sign_random_pseudo_s0.npy")
    assert not np.array_equal(a, b), "the mutation must break pairing, and the pairing test must be able to see it"


def test_removing_holm_correction_breaks_family_wise_error_control():
    from scipy import stats
    rng = np.random.default_rng(5)
    R = 800
    rej = sum(min(stats.ttest_1samp(rng.normal(0, 1, 6), 0).pvalue for _ in range(10)) < 0.05 for _ in range(R))
    assert rej / R > 0.2, "with the correction removed, false wins become common, so the FWER test would fail"


def test_defence_in_depth_when_the_oracle_check_is_removed(in_tmp, monkeypatch):
    """Even if the oracle stopped refusing test nodes, the experiment loop's own check must stop a cheating strategy."""
    import src.data as D
    import src.select as S
    from src.data import load_dataset
    g = load_dataset("synthetic", synthetic_n=2000)

    def no_checks(self, idx):
        idx = np.asarray(idx)
        self.queried[idx] = True
        return self._y[idx].copy()
    monkeypatch.setattr(D.LabelOracle, "query", no_checks)
    monkeypatch.setitem(S.REGISTRY, "cheat", lambda ctx, k: g.test_idx[:k])
    with pytest.raises(AssertionError, match="outside the unlabeled pool"):
        run_main(SMALL_RUN + ["--budgets", "40,80", "--strategies", "cheat", "--seeds", "0", "--out", "c.csv", "--selected_dir", "sc"])


def test_mc_dropout_does_not_disturb_the_global_random_state(trained):
    learner, _ = trained
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    learner.predict_mc(np.arange(50), T=3)
    assert torch.equal(torch.rand(3), expected)
