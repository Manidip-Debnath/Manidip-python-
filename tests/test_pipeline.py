"""Black-box and integration tests: run the public entry points end to end on small synthetic graphs and check
the outputs, without looking inside. Includes adversarial (leakage) tests, resume behaviour, determinism,
planted-effect tests for the statistics, and cross-module consistency."""
import os

import numpy as np
import pandas as pd
import pytest

from conftest import SMALL_RUN
from src.analyze import analyze_one, declare_primary, primary_test
from src.analyze import main as analyze_main
from src.run import main as run_main

pytestmark = pytest.mark.blackbox
BUDGETS = "40,80,160"
STRATS = "random,entropy,typiclust,shift_margin"


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    old = os.getcwd()
    os.chdir(d)
    run_main(SMALL_RUN + ["--budgets", BUDGETS, "--strategies", STRATS, "--ssl", "none,pseudo", "--seeds", "0,1",
                          "--cs", "--out", "r.csv", "--selected_dir", "sel"])
    yield d
    os.chdir(old)


def test_results_file_invariants(run_dir):
    df = pd.read_csv(run_dir / "r.csv")
    assert len(df) == 4 * 2 * 2 * 3
    assert (df.n_queried == df.n_labeled).all()
    assert set(df.n_labeled) == {40, 80, 160}
    assert df.acc.between(0, 1).all() and df.acc_cs.between(0, 1).all()
    assert df.cfg.nunique() == 1


def test_all_strategies_identical_at_first_budget(run_dir):
    df = pd.read_csv(run_dir / "r.csv")
    first = df[df.n_labeled == 40].groupby(["ssl", "seed"]).acc.nunique()
    assert (first == 1).all()


def test_random_buys_same_nodes_with_and_without_pseudo_labels(run_dir):
    for s in (0, 1):
        a = np.load(run_dir / f"sel/synthetic_sign_random_none_s{s}.npy")
        b = np.load(run_dir / f"sel/synthetic_sign_random_pseudo_s{s}.npy")
        assert np.array_equal(a, b), "the semi-supervised comparison must be paired"


def test_bought_sets_are_unique_pool_nodes_sharing_the_initial_set(run_dir):
    from src.data import load_dataset
    g = load_dataset("synthetic", synthetic_n=2000)
    init = None
    for f in sorted(os.listdir(run_dir / "sel")):
        b = np.load(run_dir / "sel" / f)
        assert len(b) == 160 and len(np.unique(b)) == 160 and np.isin(b, g.pool_idx).all()
        if f.endswith("_s0.npy"):
            init = b[:40] if init is None else init
            assert np.array_equal(np.sort(b[:40]), np.sort(init))


def test_resume_skips_finished_runs_and_new_settings_rerun(run_dir):
    n0 = len(pd.read_csv(run_dir / "r.csv"))
    run_main(SMALL_RUN + ["--budgets", BUDGETS, "--strategies", "random", "--ssl", "none", "--seeds", "0", "--cs",
                          "--out", "r.csv", "--selected_dir", "sel"])
    assert len(pd.read_csv(run_dir / "r.csv")) == n0
    run_main(SMALL_RUN + ["--budgets", BUDGETS, "--strategies", "random", "--ssl", "none", "--seeds", "0", "--cs",
                          "--hidden", "16", "--out", "r.csv", "--selected_dir", "sel_h16"])
    df = pd.read_csv(run_dir / "r.csv")
    assert len(df) == n0 + 3 and df.cfg.nunique() == 2


def test_runs_are_deterministic(in_tmp):
    args = SMALL_RUN + ["--budgets", "40,80", "--strategies", "random,margin,bald", "--seeds", "0"]
    run_main(args + ["--out", "a.csv", "--selected_dir", "sa"])
    run_main(args + ["--out", "b.csv", "--selected_dir", "sb"])
    a, b = pd.read_csv("a.csv"), pd.read_csv("b.csv")
    assert np.array_equal(a.acc.values, b.acc.values)


def test_a_cheating_strategy_that_picks_test_nodes_is_stopped(in_tmp, monkeypatch):
    import src.select as S
    from src.data import load_dataset
    g = load_dataset("synthetic", synthetic_n=2000)
    monkeypatch.setitem(S.REGISTRY, "cheat", lambda ctx, k: g.test_idx[:k])
    with pytest.raises(AssertionError):
        run_main(SMALL_RUN + ["--budgets", "40,80", "--strategies", "cheat", "--seeds", "0", "--out", "c.csv", "--selected_dir", "sc"])


def test_analysis_integrity_checks_pass_on_a_clean_run(run_dir):
    res = analyze_main([str(run_dir / "r.csv"), "--outdir", str(run_dir / "fig")])
    sc = res["sanity"]
    assert (sc.status == "PASS").all(), sc.to_string()
    assert sc.check.str.contains("other training configurations excluded").any(), "the resume test added a 2nd configuration"
    for f in ("stats.csv", "power.csv", "summary.csv", "aulc_and_labels_needed.csv", "learning_curves.png"):
        assert (run_dir / "fig" / f).exists()


def _fake(effect, seeds=8, budgets=(20, 40, 80, 160, 320), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(seeds):
        base = rng.normal(0, 0.01, len(budgets))
        for strat, eff in (("random", 0.0), ("winner", effect), ("null", 0.0)):
            for j, n in enumerate(budgets):
                acc = 0.5 + 0.08 * np.log10(n) + base[j] + eff + rng.normal(0, 0.004)
                rows.append(dict(dataset="fake", model="sign", strategy=strat, ssl="none", seed=s, n_labeled=n, frac_of_nodes=n / 1e4,
                                 pool_frac=n / 2000, acc=acc, macro_f1=acc, acc_cs=np.nan, f1_cs=np.nan, train_time=1, select_time=1,
                                 pl_count=0, pl_acc=np.nan, n_queried=n, cfg="x"))
    return pd.DataFrame(rows)


def test_statistics_detect_a_planted_effect_and_ignore_a_null_one(in_tmp):
    res = analyze_one(_fake(0.02), "out", -2)
    st = res["stats"]
    last = st[st.n_labeled == 320].set_index("run")
    assert last.loc["winner", "holm_p"] < 0.05 and last.loc["winner", "ci95_lo"] > 0
    assert last.loc["null", "holm_p"] > 0.05
    assert res["aulc"].set_index("run").loc["winner", "savings_factor_at_ref"] > 1


def test_primary_endpoint_and_preregistration(in_tmp):
    df = _fake(0.02)
    df["run"] = df.strategy
    prim = primary_test(df, "winner:aulc", [20, 40, 80, 160, 320])
    assert prim.mean_diff_pts.iloc[0] == pytest.approx(2.0, abs=0.5) and prim.ttest_p.iloc[0] < 0.01
    rec = declare_primary("pre.json", "winner:aulc", "missing.csv")
    assert rec["results_existed_at_declaration"] is False
    again = declare_primary("pre.json", "null:aulc", "missing.csv")
    assert again["primary"] == "winner:aulc", "a declaration can never be silently replaced"


def test_declaration_ignores_results_from_an_older_version(in_tmp):
    from src.run import FIELDS
    open("old.csv", "w").write("dataset,model,acc\ncora,sign,0.5\n")
    assert declare_primary("p1.json", "margin:aulc", "old.csv")["results_existed_at_declaration"] is False
    open("cur.csv", "w").write(",".join(FIELDS) + "\n" + ",".join(["x"] * len(FIELDS)) + "\n")
    assert declare_primary("p2.json", "margin:aulc", "cur.csv")["results_existed_at_declaration"] is True


def test_cross_module_consistency_perclass_and_transfer_reproduce_main_run(run_dir):
    """Retraining on the saved bought labels must give exactly the accuracy logged by the main run."""
    from src.deep import transfer_main
    from src.extras import perclass_main
    df = pd.read_csv(run_dir / "r.csv")
    want = df[(df.strategy == "entropy") & (df.ssl == "none") & (df.seed == 0) & (df.n_labeled == 160) & (df.cfg == df.cfg.iloc[0])].acc.iloc[0]
    common = ["--dataset", "synthetic", "--synthetic_n", "2000", "--hidden", "32", "--epochs", "5", "--min_steps", "30", "--device", "cpu"]
    pc, _ = perclass_main(common + ["--selected_dir", str(run_dir / "sel"), "--strategies", "entropy", "--budget", "160",
                                    "--sel_seed", "0", "--outdir", str(run_dir / "pc")])
    y = pc.groupby("strategy").apply(lambda d: (d.acc * d.support).sum() / d.support.sum(), include_groups=False).iloc[0]
    assert y == pytest.approx(want, abs=1e-9)
    d, _ = transfer_main(common + ["--selected_dir", str(run_dir / "sel"), "--strategies", "random,entropy", "--budget", "160",
                                   "--sel_seeds", "0", "--models", "sign", "--outdir", str(run_dir / "tr")])
    assert d[(d.strategy == "entropy")].acc.iloc[0] == pytest.approx(want, abs=1e-9)


def test_report_and_checklist_run(run_dir):
    import shutil
    from src.report import check_requirements, report_main
    root = run_dir / "results"
    (root / "synthetic").mkdir(parents=True, exist_ok=True)
    shutil.copy(run_dir / "r.csv", root / "synthetic" / "results.csv")
    analyze_main([str(root / "synthetic" / "results.csv"), "--outdir", str(root / "synthetic" / "figures")])
    md = report_main(["--dataset", "synthetic", "--results_root", str(root)])
    assert "# Label-efficient learning" in md and "nan%" not in md
    chk = check_requirements("synthetic", str(root))
    assert {"DONE", "MISSING"} <= set(chk.status)


def test_interim_look_is_recorded_and_adjusts_the_primary_p_values(in_tmp):
    """Adding seeds after an inconclusive look inflates false positives; the final analysis must say so and report
    p-values adjusted for the number of looks, while keeping the original declaration untouched."""
    from src.analyze import record_interim_look
    df = _fake(0.004, seeds=6)
    declare_primary("pre.json", "winner:aulc", "missing.csv")
    first = analyze_one(df.copy(), "out1", -2, prereg="pre.json")["primary"]
    assert "ttest_p_adj_looks" not in first
    rec = record_interim_look("pre.json", "milestone: 3 seeds")
    record_interim_look("pre.json", "milestone: 3 seeds")                      # idempotent
    assert len(rec["interim_looks"]) == 1 and rec["declared_at"] == first.declared_at.iloc[0]
    prim = analyze_one(df.copy(), "out2", -2, prereg="pre.json")["primary"]
    assert prim.looks.iloc[0] == 2
    assert prim.ttest_p_adj_looks.iloc[0] == pytest.approx(min(1.0, 2 * prim.ttest_p.iloc[0]))
    assert prim.perm_p_adj_looks.iloc[0] == pytest.approx(min(1.0, 2 * prim.perm_p.iloc[0]))


def test_analysis_survives_a_strategy_without_the_largest_budget(in_tmp):
    """Regression: the cost plot looked up every strategy at the largest budget and crashed with a KeyError."""
    df = _fake(0.02, seeds=4)
    extra = df[(df.strategy == "null") & (df.n_labeled < 320)].assign(strategy="partial")
    res = analyze_one(pd.concat([df, extra], ignore_index=True), "out", -2)
    assert "partial" in set(res["cost"].index)


def test_checklist_counts_switch_study_and_ignores_pilot_datasets(in_tmp):
    from src.report import check_requirements
    os.makedirs("results/ogbn-arxiv", exist_ok=True)
    os.makedirs("results/cora", exist_ok=True)
    df = _fake(0.0, seeds=3).assign(strategy=lambda d: d.strategy.replace({"winner": "typiclust", "null": "margin"}))  # "null" reads back as NaN
    df.to_csv("results/ogbn-arxiv/results.csv", index=False)
    df.to_csv("results/cora/results.csv", index=False)
    ck = check_requirements("ogbn-arxiv", "results").set_index("requirement")
    assert ck.loc["Budget-aware selection (TypiClust and switch)", "status"] == "PARTIAL"
    assert ck.loc["Second real dataset (OGB)", "status"] == "MISSING", "a pilot dataset is not a second real dataset"
    df.assign(strategy="switch").to_csv("results/ogbn-arxiv/results_switch.csv", index=False)
    os.makedirs("results/ogbn-products", exist_ok=True)
    df.to_csv("results/ogbn-products/results.csv", index=False)
    ck = check_requirements("ogbn-arxiv", "results").set_index("requirement")
    assert ck.loc["Budget-aware selection (TypiClust and switch)", "status"] == "DONE"
    assert ck.loc["Second real dataset (OGB)", "status"] == "DONE"
