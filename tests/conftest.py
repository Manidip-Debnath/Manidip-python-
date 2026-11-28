"""Shared fixtures. Everything runs on small synthetic graphs, so the suite needs no download and runs on CPU."""
import os

import numpy as np
import pytest
import torch

from src.data import make_synthetic, make_synthetic_shift
from src.learners import TrainCfg, make_learner


@pytest.fixture(scope="session")
def g():
    return make_synthetic(n=2000, num_classes=5, feat_dim=16, seed=0)


@pytest.fixture(scope="session")
def g_shift():
    return make_synthetic_shift(n=4000, num_classes=5, feat_dim=16, seed=0)


@pytest.fixture(scope="session")
def tiny_cfg():
    return TrainCfg(hidden=32, dropout=0.3, lr=1e-2, weight_decay=1e-4, epochs=5, min_steps=30, batch_size=256)


@pytest.fixture(scope="session")
def trained(g, tiny_cfg):
    """A SIGN learner trained on 100 random pool nodes."""
    torch.manual_seed(0)
    learner = make_learner("sign", g, tiny_cfg, "cpu", 2)
    lab = np.random.default_rng(0).choice(g.pool_idx, 100, replace=False)
    learner.fit(lab, g.y.numpy()[lab], None, 0)
    return learner, lab


@pytest.fixture()
def in_tmp(tmp_path):
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


SMALL_RUN = ["--dataset", "synthetic", "--synthetic_n", "2000", "--hidden", "32", "--epochs", "5", "--min_steps", "30",
             "--max_batch", "40", "--cand_size", "400", "--device", "cpu"]
