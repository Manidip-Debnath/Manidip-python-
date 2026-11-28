"""Export results as LaTeX for the milestone and final report.

Writes results/<dataset>/latex/:
  results_tables.tex  number macros (\\resPrimaryDiff, \\resRandomFirst, ...) and ready-made tables
                      (Gate 1, learning curve, gain over random, Correct & Smooth, explainers, power)
  *.png               the figures the tables refer to, ready to upload to Overleaf

In milestone.tex add  \\input{results_tables.tex}  after \\begin{document}, then use e.g.
\\resPrimaryDiff in the text and \\resTableGaps where a table should appear. The tables use the colours
and \\tablehead / \\hd macros defined in milestone.tex; a fallback definition is included so the file also
works in a plain document. Every number comes from the CSV files; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import pandas as pd

PRETTY = {"random": "random", "entropy": "entropy", "margin": "margin", "coreset": "core-set", "degree": "degree",
          "pagerank": "PageRank", "badge": "BADGE", "balanced_entropy": "balanced entropy", "cluster_margin": "cluster-margin",
          "age": "AGE", "bald": "BALD", "typiclust": "TypiClust", "switch": "switch", "shift_margin": "shift-margin"}


ALL_KEYS = ["dataset", "seeds", "strategies", "budgets", "first budget", "last budget", "baseline mlp", "baseline sign", "baseline sage",
            "random first", "random last", "best run", "best acc", "primary strategy", "primary metric", "primary diff", "primary lo",
            "primary hi", "primary p", "primary seeds", "primary verdict", "primary declared", "primary looks", "primary p adj", "primary perm p", "primary perm p adj",
            "n significant", "mde",
            "seeds for one point", "comparisons", "cs gain random", "cs negative interactions", "gnnexplainer flip", "random flip"]
ALL_TABLES = {"\\resTableGate": "baseline (Gate 1)", "\\resTableCurve": "analysis", "\\resTableGaps": "analysis",
              "\\resTableCS": "Correct & Smooth", "\\resTableExplain": "explainability"}


def _read_csv(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def pretty_run(r):
    base, ssl = (r[:-4], True) if str(r).endswith("+ssl") else (r, False)
    return esc(PRETTY.get(base, base)) + (" + pseudo-labels" if ssl else "")


def num(v, d=2, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"${v:+.{d}f}$" if sign else f"{v:.{d}f}"  # math mode: a real minus sign in running text


def pval(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def macro_name(key):
    """LaTeX command names may contain letters only."""
    out, up = "", True
    for ch in key:
        if ch.isalpha():
            out += ch.upper() if up else ch
            up = False
        else:
            up = True
    return "res" + out


def _table(name, caption, label, colspec, header, rows, note=""):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"\\newcommand{{\\{name}}}{{%\n\\begin{{table}}[!htbp]\\centering\\small\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\rowcolors{{2}}{{accentlight}}{{white}}\n\\begin{{tabular}}{{{colspec}}}\n\\tablehead "
            + " & ".join(f"\\hd{{{h}}}" for h in header) + r" \\" + "\n" + body + "\n\\end{tabular}"
            + (f"\n\\par\\smallskip{{\\footnotesize {note}}}" if note else "") + "\n\\end{table}}\n")


def latex_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--results_root", default="results")
    p.add_argument("--out", default="", help="output folder (default results/<dataset>/latex)")
    p.add_argument("--max_rows", type=int, default=12, help="gain table: keep the best and worst rows up to this many")
    a = p.parse_args(argv)
    d = os.path.join(a.results_root, a.dataset)
    F, E = f"{d}/figures", f"{d}/explain"
    out = a.out or os.path.join(d, "latex")
    os.makedirs(out, exist_ok=True)
    df = _read_csv(f"{d}/results.csv")
    if df is None:
        raise SystemExit(f"{d}/results.csv not found: run the experiment and the analysis first")
    summ, st, prim = _read_csv(f"{F}/summary.csv"), _read_csv(f"{F}/stats.csv"), _read_csv(f"{F}/primary.csv")
    base, cs, em, pw = _read_csv(f"{d}/baselines.csv"), _read_csv(f"{F}/cs.csv"), _read_csv(f"{E}/explain_methods_summary.csv"), _read_csv(f"{F}/power.csv")

    M = {"dataset": esc(a.dataset), "seeds": str(df.seed.nunique()), "strategies": str(df.strategy.nunique()),
         "budgets": ", ".join(f"{int(b):,}".replace(",", "{,}") for b in sorted(df.n_labeled.unique()))}
    budgets = sorted(df.n_labeled.unique())
    M["first budget"], M["last budget"] = f"{int(budgets[0]):,}".replace(",", "{,}"), f"{int(budgets[-1]):,}".replace(",", "{,}")
    tables = []

    # Gate 1
    if base is not None:
        rows = []
        for r in base.itertuples():
            pub = getattr(r, "published_test_acc", np.nan)
            gate = str(getattr(r, "gate1", "n/a"))
            mark = {"PASS": r"\textcolor{okgreen}{\textbf{pass}}", "FAIL": r"\textcolor{red}{\textbf{fail}}"}.get(gate, "no reference")
            rows.append([esc(r.model.upper() if r.model != "sage" else "GraphSAGE"), f"{100 * r.test_acc:.2f}",
                         "--" if pd.isna(pub) else f"{100 * pub:.2f}", "--" if pd.isna(pub) else num(100 * (r.test_acc - pub), 2, True), mark])
            M[f"baseline {r.model}"] = f"{100 * r.test_acc:.2f}"
        tables.append(_table("resTableGate", f"Gate 1: models trained on all {int(base.n_train.iloc[0]):,} pool labels".replace(",", "{,}")
                             + " versus the OGB leaderboard (test accuracy, \\%).", "tab:gate", "@{}lrrrc@{}",
                             ["Model", "Ours", "Published", "Gap", "Gate 1"], rows))

    # learning curve
    if summ is not None:
        r = summ[summ.run == "random"].sort_values("n_labeled")
        if len(r):
            M["random first"], M["random last"] = f"{100 * r.acc_mean.iloc[0]:.1f}", f"{100 * r.acc_mean.iloc[-1]:.1f}"
        last = summ[summ.n_labeled == budgets[-1]].sort_values("acc_mean", ascending=False)
        best = last[last.run != "random"].iloc[0] if (last.run != "random").any() else None
        if best is not None:
            M["best run"], M["best acc"] = pretty_run(best.run), f"{100 * best.acc_mean:.1f}"
        show = ["random"] + ([best.run] if best is not None else [])
        rows = []
        for b in budgets:
            row = [f"{int(b):,}".replace(",", "{,}")]
            for run in show:
                v = summ[(summ.run == run) & (summ.n_labeled == b)]
                row.append(f"{100 * v.acc_mean.iloc[0]:.1f} $\\pm$ {100 * v.acc_std.iloc[0]:.1f}" if len(v) else "--")
            rows.append(row)
        tables.append(_table("resTableCurve", "Test accuracy (\\%, mean $\\pm$ standard deviation over seeds) by label budget.",
                             "tab:curve", "@{}r" + "r" * len(show) + "@{}", ["Labels"] + [pretty_run(s) for s in show], rows))

    # primary
    if prim is not None and "mean_diff_pts" in prim:
        q = prim.iloc[0]
        s_, m_ = str(q.primary).split(":")
        M.update({"primary strategy": pretty_run(s_), "primary metric": "area under the learning curve" if m_ == "aulc" else "final accuracy",
                  "primary diff": num(q.mean_diff_pts, 2, True), "primary lo": num(q.ci95_lo_pts, 2, True), "primary hi": num(q.ci95_hi_pts, 2, True),
                  "primary p": pval(q.ttest_p), "primary seeds": str(int(q.n_seeds)),
                  "primary verdict": "significant" if q.ttest_p < 0.05 else "not significant",
                  "primary declared": ("before the results existed" if bool(q.get("declared_before_results", False)) else "after results already existed (exploratory)"),
                  "primary perm p": pval(q.perm_p),
                  "primary looks": str(int(q["looks"])) if "looks" in q and pd.notna(q["looks"]) else "1",
                  "primary p adj": pval(q["ttest_p_adj_looks"]) if "ttest_p_adj_looks" in q and pd.notna(q["ttest_p_adj_looks"]) else pval(q.ttest_p),
                  "primary perm p adj": pval(q["perm_p_adj_looks"]) if "perm_p_adj_looks" in q and pd.notna(q["perm_p_adj_looks"]) else pval(q.perm_p)})

    # gains over random at the largest budget
    if st is not None and len(st):
        g = st[st.n_labeled == st.n_labeled.max()].sort_values("mean_gap", ascending=False)
        omitted = 0
        if len(g) > a.max_rows:
            top, bot = a.max_rows - a.max_rows // 3, a.max_rows // 3
            omitted = len(g) - top - bot
            g = pd.concat([g.head(top), g.tail(bot)])
        rows = []
        for r in g.itertuples():
            sig = (not pd.isna(r.holm_p)) and r.holm_p < 0.05
            b = (lambda x: f"\\textbf{{{x}}}") if sig else (lambda x: x)
            rows.append([b(pretty_run(r.run)), b(f"${100 * r.mean_gap:+.2f}$"), f"$[{100 * r.ci95_lo:+.2f},\\ {100 * r.ci95_hi:+.2f}]$", b(pval(r.holm_p))])
        n = int(g.n_labeled.iloc[0])
        tables.append(_table("resTableGaps", f"Accuracy gain over random at {n:,} labels (points, paired over {int(g.n_seeds.max())} seeds). ".replace(",", "{,}")
                             + "Bold: significant after Holm correction.", "tab:gaps", "@{}lrcr@{}", ["Strategy", "Gain", "95\\% CI", "Holm $p$"], rows,
                             note=f"{omitted} runs in the middle of the ranking are omitted; all are in stats.csv." if omitted else ""))
        M["n significant"] = str(int((g.holm_p < 0.05).sum()))

    # power
    if pw is not None and len(pw):
        M["mde"] = f"{pw.min_detectable_pts_bonferroni.median():.1f}"
        M["seeds for one point"] = f"{pw.seeds_for_1pt_bonferroni.median():.0f}"
        M["comparisons"] = str(int(pw.comparisons.iloc[0]))

    # Correct & Smooth
    if cs is not None and len(cs):
        c = cs[cs.n_labeled == cs.n_labeled.max()].sort_values("cs_gain_pts", ascending=False)
        rows = [[pretty_run(r.strategy), f"{100 * r.acc:.1f}", f"{100 * r.acc_cs:.1f}", f"${r.cs_gain_pts:+.2f}$",
                 "--" if r.strategy == "random" else f"${r.interaction_pts:+.2f}$"] for r in c.itertuples()]
        tables.append(_table("resTableCS", f"Correct \\& Smooth at {int(c.n_labeled.iloc[0]):,} labels: accuracy (\\%) without and with it, its gain, and the change in each strategy's gain over random (interaction, points).".replace(",", "{,}"),
                             "tab:cs", "@{}lrrrr@{}", ["Strategy", "Model", "+ C\\&S", "Gain", "Interaction"], rows))
        rr = c[c.strategy == "random"]
        if len(rr):
            M["cs gain random"] = num(rr.cs_gain_pts.iloc[0], 2, True)
        nonr = c[c.strategy != "random"]
        M["cs negative interactions"] = f"{int((nonr.interaction_pts < 0).sum())} of {len(nonr)}"

    # explainers
    if em is not None and len(em):
        e = em[em.protocol == "remove"].sort_values("flip", ascending=False)
        rows = [[esc(r.method), f"{r.flip:.3f}", f"{r.keep:.3f}"] for r in e.itertuples()]
        tables.append(_table("resTableExplain", "Explanation fidelity (top 5 edges): necessity and sufficiency, averaged over nodes, models and budgets.",
                             "tab:explain", "@{}lrr@{}", ["Method", "Necessity (flip rate)", "Sufficiency (kept)"], rows))
        gx, rnd = e[e.method == "GNNExplainer"], e[e.method == "random edges"]
        if len(gx) and len(rnd):
            M["gnnexplainer flip"], M["random flip"] = f"{gx.flip.iloc[0]:.2f}", f"{rnd.flip.iloc[0]:.2f}"

    # Every macro and table always exists, so a report that uses one never fails to compile when a result is missing.
    for k in ALL_KEYS:
        M.setdefault(k, "--")
    have = {t.split("{")[1].split("}")[0] for t in tables}
    for name, step in ALL_TABLES.items():
        if name not in have:
            tables.append(f"\\newcommand{{{name}}}{{\\par\\noindent\\fbox{{\\small Table not available yet: run the {esc(step)} step and export again.}}\\par}}\n")
    lines = ["% Generated by src/latex.py from the result files. Do not edit by hand: re-run the export instead.",
             f"% Dataset: {a.dataset}",
             r"\providecommand{\tablehead}{}\providecommand{\hd}[1]{\textbf{#1}}",
             r"\providecolor{accentlight}{HTML}{EEF2F7}\providecolor{okgreen}{HTML}{1E7B34}", ""]
    for k, v in M.items():
        lines.append(f"\\providecommand{{\\{macro_name(k)}}}{{{v}}}  % {k}")
    lines.append("")
    lines += tables
    open(os.path.join(out, "results_tables.tex"), "w").write("\n".join(lines) + "\n")

    figs = [(f"{F}/learning_curves.png", "learning_curves.png"), (f"{F}/gap_to_random.png", "gap_to_random.png"),
            (f"{F}/cs.png", "cs.png"), (f"{E}/explain_methods.png", "explain_methods.png"), (f"{F}/shift_study.png", "shift_study.png")]
    copied = []
    for src, name in figs:
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out, name))
            copied.append(name)
    print(f"wrote {out}/results_tables.tex with {len(M)} number macros and {len(tables)} tables; figures copied: {', '.join(copied) or 'none'}")
    print("macros:", ", ".join(f"\\{macro_name(k)}" for k in M))
    print("tables:", ", ".join(t.split("{")[1].split("}")[0] for t in tables))
    return M


if __name__ == "__main__":
    latex_main()
