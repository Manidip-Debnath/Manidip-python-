"""Black-box smoke tests: every public entry point runs on tiny inputs and writes the files it promises."""
import os

import numpy as np
import pandas as pd
import pytest

from conftest import SMALL_RUN
from src.run import main as run_main

pytestmark = pytest.mark.blackbox
COMMON = ["--dataset", "synthetic", "--synthetic_n", "2000", "--hidden", "32", "--epochs", "5", "--min_steps", "30", "--device", "cpu"]


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    d = tmp_path_factory.mktemp("ep")
    old = os.getcwd()
    os.chdir(d)
    run_main(SMALL_RUN + ["--budgets", "20,40,80,160", "--strategies", "random,entropy,margin", "--ssl", "none,pseudo",
                          "--seeds", "0,1,2", "--out", "r.csv", "--selected_dir", "sel", "--cs"])
    yield d
    os.chdir(old)


def test_baseline_with_all_three_models(ws):
    from src.baseline import main as baseline_main
    baseline_main(["--dataset", "synthetic", "--synthetic_n", "2000", "--models", "mlp,sign,sage", "--epochs", "2", "--out", "b.csv"])
    b = pd.read_csv("b.csv")
    assert list(b.model) == ["mlp", "sign", "sage"] and b.test_acc.between(0, 1).all()
    assert (b.gate1 == "no reference").all()


def test_graphsage_experiment(ws):
    run_main(SMALL_RUN + ["--model", "sage", "--fanouts", "3,3", "--budgets", "40,80", "--strategies", "random,margin,bald",
                          "--seeds", "0", "--out", "s.csv", "--selected_dir", "ssage"])
    s = pd.read_csv("s.csv")
    assert (s.n_queried == s.n_labeled).all() and set(s.model) == {"sage"}


def test_profile(ws):
    from src.deep import profile_main
    info = profile_main(["--dataset", "synthetic_shift", "--synthetic_n", "20000", "--outdir", "f"])
    assert info["pool_vs_test_domain_AUC"] > 0.6 and info["class_prior_TV_pool_vs_test"] > 0.1 and os.path.exists("f/profile.png")
    assert info["accuracy_ceiling_from_label_coverage"] == 1.0


def test_setdiag(ws):
    from src.deep import setdiag_main
    d = setdiag_main(["--dataset", "synthetic", "--synthetic_n", "2000", "--selected_dir", "sel", "--strategies", "random,entropy",
                      "--budgets", "40,160", "--sel_seeds", "0,1", "--outdir", "f"])
    assert len(d) == 2 * 2 * 2 and d.classes_with_5plus.le(d.classes_total).all()


def test_ssl_analysis(ws):
    from src.deep import ssl_main
    cal, cur, gr = ssl_main(COMMON + ["--selected_dir", "sel", "--strategies", "random,entropy", "--budget", "160",
                                      "--thr_grid", "0.7,0.9", "--ratio_grid", "1,2", "--outdir", "f"])
    # per strategy: one class-balanced column plus one column per threshold, times the caps
    assert len(gr) == 2 * (1 + 2) * 2 and cal.ece.between(0, 1).all()
    assert set(gr["mode"]) == {"balanced", "threshold"} and gr[gr["mode"] == "balanced"].thr.isna().all()
    assert (cur.groupby("strategy").coverage.apply(lambda c: (np.diff(c.values) <= 1e-12).all())).all(), "coverage falls as the threshold rises"


def test_curvefit(ws):
    from src.deep import curvefit_main
    out = curvefit_main(["r.csv", "--outdir", "f", "--boot", "20"])
    assert out is not None and os.path.exists("f/curvefit.png")


def test_robustness(ws):
    from src.deep import robust_main
    base = SMALL_RUN + ["--budgets", "40,160", "--strategies", "random,entropy", "--ssl", "none", "--seeds", "0,1", "--out", "rb.csv", "--selected_dir", "srb"]
    run_main(base + ["--hidden", "16"])
    run_main(base + ["--label_noise", "0.3"])
    t, s = robust_main(["--main_csv", "r.csv", "--robust_csv", "rb.csv", "--names", "small,noisy", "--outdir", "f"])
    assert set(s.variant) == {"small", "noisy"}


def test_correct_and_smooth_analysis(ws):
    from src.deep import cs_main
    t = cs_main(["r.csv", "--outdir", "f"])
    assert {"cs_gain_pts", "interaction_pts"} <= set(t.columns)


def test_ablation(ws):
    from src.extras import ablation_main
    out = ablation_main(["r.csv", "--outdir", "f"])
    assert out.condition.nunique() == 4


def test_explain_end_to_end(ws):
    from src.explain import explain_main
    explain_main(["--dataset", "synthetic", "--synthetic_n", "2000", "--selected_dir", "sel", "--strategies", "random,entropy",
                  "--budgets", "40,160", "--n_explain", "8", "--train_steps", "20", "--explainer_epochs", "10", "--ig_steps", "4",
                  "--fanouts", "4,3", "--out_dir", "ex"])
    for f in ("explain_summary.csv", "explain_stability.csv", "explain_methods_summary.csv", "explain_sanity_nodes.csv", "explain_methods.png"):
        assert os.path.exists(f"ex/{f}"), f
    m = pd.read_csv("ex/explain_methods_summary.csv")
    assert set(m.protocol) == {"remove", "mask"} and {"GNNExplainer", "integrated gradients", "occlusion", "random edges"} <= set(m.method)


def test_shift_study(ws):
    from src.deep import scope_main
    base = SMALL_RUN + ["--budgets", "40,80", "--strategies", "random,shift_margin", "--ssl", "none,pseudo", "--seeds", "0,1",
                        "--out", "sh.csv", "--selected_dir", "ssh", "--dataset", "synthetic_shift", "--synthetic_n", "4000"]
    for scope, mode in (("pool", "threshold"), ("pool", "balanced"), ("all", "balanced")):
        run_main(base + ["--ssl_scope", scope, "--ssl_mode", mode])
    t = scope_main(["sh.csv", "--names", "pool+threshold,pool+balanced,all+balanced", "--outdir", "f"])
    assert set(t.setting) == {"pool+threshold", "pool+balanced", "all+balanced"}
    assert (t[t.setting == "pool+threshold"].diff_vs_reference_pts == 0).all()


def test_transductive_pseudo_labels(ws):
    run_main(SMALL_RUN + ["--budgets", "40,80", "--strategies", "random", "--ssl", "pseudo", "--ssl_scope", "all", "--seeds", "0",
                          "--out", "tr.csv", "--selected_dir", "str"])
    assert (pd.read_csv("tr.csv").pl_count > 0).all()


def test_latex_export_compiles_and_is_traceable(ws):
    import shutil
    import subprocess
    from src.analyze import main as analyze_main
    from src.latex import latex_main
    root = ws / "results"
    (root / "synthetic").mkdir(parents=True, exist_ok=True)
    shutil.copy(ws / "r.csv", root / "synthetic" / "results.csv")
    analyze_main([str(root / "synthetic" / "results.csv"), "--outdir", str(root / "synthetic" / "figures")])
    M = latex_main(["--dataset", "synthetic", "--results_root", str(root)])
    tex = (root / "synthetic" / "latex" / "results_tables.tex").read_text()
    for name in ("\\resTableGaps", "\\resTableCurve", "\\resRandomFirst", "\\resSeeds"):
        assert name in tex
    summ = pd.read_csv(root / "synthetic" / "figures" / "summary.csv")
    first = summ[summ.run == "random"].sort_values("n_labeled").acc_mean.iloc[0]
    assert M["random first"] == f"{100 * first:.1f}", "macros must come straight from the result files"
    if shutil.which("pdflatex"):
        doc = root / "synthetic" / "latex" / "doc.tex"
        doc.write_text("\\documentclass{article}\\usepackage[table]{xcolor}\\usepackage{booktabs}\\begin{document}"
                       "\\input{results_tables.tex}\\resRandomFirst\\ \\resPrimaryDiff\\ \\resTableGaps\\resTableCurve\\resTableCS\\resTableGate\\end{document}")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=doc.parent, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:]


def test_progress_is_reported(in_tmp, capsys):
    run_main(SMALL_RUN + ["--budgets", "40,80", "--strategies", "random,margin", "--seeds", "0", "--out", "p.csv", "--selected_dir", "sp"])
    out = capsys.readouterr().out
    assert "0 of 2 runs already done" in out and "PROGRESS 2/2" in out
    run_main(SMALL_RUN + ["--budgets", "40,80", "--strategies", "random,margin", "--seeds", "0", "--out", "p.csv", "--selected_dir", "sp"])
    assert "2 of 2 runs already done; 0 to go" in capsys.readouterr().out
