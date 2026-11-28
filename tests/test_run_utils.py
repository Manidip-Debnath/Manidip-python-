"""Unit tests for budget parsing, configuration hashing and the outdated-file guard in src/run.py."""
import os

import pytest

from src.run import FIELDS, archive_if_outdated, cfg_hash, parse_args, parse_budgets

pytestmark = pytest.mark.unit


def test_budget_formats():
    assert parse_budgets("0.01,p0.5,30", 1000, 200) == [10, 30, 100]


def test_budgets_sorted_and_deduplicated():
    assert parse_budgets("50,20,20,0.02", 1000, 200) == [20, 50]


def test_budgets_larger_than_pool_are_dropped_loudly(capsys):
    assert parse_budgets("10,500", 1000, 100) == [10]
    assert "dropped" in capsys.readouterr().out


def test_no_valid_budget_raises():
    with pytest.raises(AssertionError):
        parse_budgets("5000", 1000, 100)


def test_warning_when_budget_eats_the_pool(capsys):
    parse_budgets("50", 1000, 100)
    assert "Selection freedom" in capsys.readouterr().out


def test_cfg_hash_tracks_training_settings_only():
    a = parse_args(["--hidden", "64"])
    a2 = parse_args(["--hidden", "64", "--out", "elsewhere.csv", "--seeds", "7"])
    b = parse_args(["--hidden", "65"])
    c = parse_args(["--hidden", "64", "--label_noise", "0.1"])
    assert cfg_hash(a) == cfg_hash(a2)
    assert len({cfg_hash(a), cfg_hash(b), cfg_hash(c)}) == 3


def test_outdated_results_file_is_moved_not_deleted(in_tmp):
    p = in_tmp / "results.csv"
    p.write_text("dataset,model,acc\ncora,sign,0.5\n")
    archive_if_outdated(str(p))
    assert not p.exists()
    moved = [f for f in os.listdir(in_tmp) if f.startswith("results.csv.old-")]
    assert len(moved) == 1 and "cora,sign,0.5" in (in_tmp / moved[0]).read_text()


def test_current_results_file_is_left_alone(in_tmp):
    p = in_tmp / "results.csv"
    p.write_text(",".join(FIELDS) + "\n")
    archive_if_outdated(str(p))
    assert p.exists()
