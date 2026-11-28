"""Turn results CSVs into figures and statistics.

Outputs (in --outdir): learning_curves.png, gap_to_random.png, cost.png, summary.csv, stats.csv,
aulc_and_labels_needed.csv, ranks.csv, sanity.csv, power.csv

Statistics notes (read before trusting a p-value):
  * Everything is paired by seed: every strategy starts from the same initial labels and uses the same
    training seeds, so the unit of replication is the seed.
  * With n seeds the smallest two-sided p-value an exact sign-flip or Wilcoxon test can ever give is
    2 / 2^n (n=3: 0.25, n=5: 0.0625, n=6: 0.031). stats.csv reports it as `min_p` so a test that cannot
    be significant is not mistaken for evidence of no effect.
  * `holm_p` corrects the t-test p-values across the strategies compared with random at the same budget.
  * AULC is computed on log10(labels), the natural axis for "how label-efficient is it"; a linear axis
    would be dominated by the last (largest) budget interval.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def run_name(r):
    return r["strategy"] + ("+ssl" if r["ssl"] == "pseudo" else "")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--ref_budget_index", type=int, default=-2, help="budget (by rank) used for 'labels needed to match random'")
    p.add_argument("--cfg", default="", help="training configuration hash to analyse (default: the one with the most rows)")
    p.add_argument("--primary", default="", help="pre-declared primary comparison 'strategy:aulc' or 'strategy:final' (tested without multiplicity correction)")
    p.add_argument("--prereg", default="", help="preregistration.json written before the experiment (see declare_primary)")
    a = p.parse_args(argv)
    full = pd.concat([pd.read_csv(f) for f in a.inputs], ignore_index=True)
    groups = list(full.groupby(["dataset", "model"]))
    out = None
    for (dataset, model), d in groups:  # never pool different datasets or models
        sub = a.outdir if len(groups) == 1 else os.path.join(a.outdir, f"{dataset}_{model}")
        print(f"\n=== {dataset} / {model} -> {sub}")
        out = analyze_one(d.copy(), sub, a.ref_budget_index, a.primary, a.prereg, a.cfg)
    return out


# --------------------------------------------------------------------------- helpers
def exact_signflip_p(v):
    """Two-sided exact paired permutation (sign-flip) test of mean = 0. Enumerates all 2^n sign patterns (n <= 16)."""
    v = np.asarray(v, float)
    n = len(v)
    if n < 2 or not np.any(v != 0):
        return np.nan
    if n > 16:
        rng = np.random.default_rng(0)
        signs = rng.choice([-1.0, 1.0], size=(20000, n))
    else:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = np.abs((signs * v).mean(1))
    return float((null >= abs(v.mean()) - 1e-15).mean())


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (NaN stays NaN)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(ok), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def t_ci(v, level=0.95):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - h, v.mean() + h


def paired_power(d, n, alpha):
    """Power of a two-sided paired t-test with standardised effect d = mean / sd of the paired differences."""
    from scipy.stats import nct
    if n < 2:
        return np.nan
    df = n - 1
    tc = stats.t.ppf(1 - alpha / 2, df)
    ncp = d * np.sqrt(n)
    return float(1 - nct.cdf(tc, df, ncp) + nct.cdf(-tc, df, ncp))


def seeds_needed(d, alpha, power=0.8, nmax=500):
    for n in range(3, nmax + 1):
        if paired_power(d, n, alpha) >= power:
            return n
    return np.nan


def min_detectable(sd, n, alpha, power=0.8):
    """Smallest true accuracy difference a paired t-test with n seeds detects with the given power."""
    if n < 2 or not sd or np.isnan(sd) or sd <= 0:
        return np.nan
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if paired_power(mid, n, alpha) < power else (lo, mid)
    return hi * sd


def first_reach(ns, accs, target):
    """Smallest n (log-linear interpolation between budgets) at which the curve reaches `target`; NaN if never."""
    ns, accs = np.asarray(ns, float), np.asarray(accs, float)
    if accs[0] >= target:
        return float(ns[0])
    for i in range(1, len(ns)):
        if accs[i] >= target:
            if accs[i] == accs[i - 1]:
                return float(ns[i])
            f = (target - accs[i - 1]) / (accs[i] - accs[i - 1])
            return float(10 ** (np.log10(ns[i - 1]) + f * (np.log10(ns[i]) - np.log10(ns[i - 1]))))
    return float("nan")


def _has_current_results(path):
    """True only if `path` holds result rows in the CURRENT format. A file from an older version is moved aside by
    the experiment, so it must not count as 'results already existed' (this was a false alarm on a real run)."""
    if not os.path.exists(path):
        return False
    try:
        from .run import FIELDS
    except ImportError:            # inside the notebook the modules are cells, so FIELDS is already a global
        FIELDS = globals()["FIELDS"]
    with open(path) as f:
        header = f.readline().strip().split(",")
        has_row = bool(f.readline().strip())
    return header == FIELDS and has_row


def declare_primary(path, primary, results_csv):
    """Write the primary comparison to `path` BEFORE the experiment runs. An existing declaration is never
    overwritten; changing your mind later is recorded, not hidden."""
    if os.path.exists(path):
        old = json.load(open(path))
        if old["primary"] != primary:
            print(f"WARNING: a different primary comparison was declared on {old['declared_at']}: '{old['primary']}'. "
                  f"It is kept; '{primary}' will be reported as exploratory.", flush=True)
        return old
    rec = dict(primary=primary, declared_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               results_existed_at_declaration=_has_current_results(results_csv))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(rec, open(path, "w"), indent=2)
    print(f"declared primary comparison: {primary}", flush=True)
    return rec


def record_interim_look(path, note):
    """Record, in the declaration file, that the primary comparison was already looked at before the final
    analysis (for example a smaller run for a milestone report). The original declaration is not changed; the
    look is appended with its own timestamp, and the final p-values are then also reported adjusted for it."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: declare the primary comparison first")
    rec = json.load(open(path))
    looks = rec.setdefault("interim_looks", [])
    if not any(l.get("note") == note for l in looks):
        looks.append(dict(note=note, recorded_at=time.strftime("%Y-%m-%d %H:%M:%S")))
        json.dump(rec, open(path, "w"), indent=2)
        print(f"recorded an interim look at the primary comparison: {note}", flush=True)
    return rec


def primary_test(df, primary, budgets):
    """Paired test of ONE pre-declared comparison against random: 'strategy:aulc' (area under the log-label
    learning curve) or 'strategy:final' (accuracy at the largest budget). No multiplicity correction is needed."""
    strat, metric = primary.split(":")
    lo, hi = np.log10(budgets[0]), np.log10(budgets[-1])

    def per_seed(run):
        out = {}
        for s, d in df[df.run == run].groupby("seed"):
            d = d.sort_values("n_labeled")
            if len(d) != len(budgets):
                continue
            out[s] = (np.trapezoid(d.acc.values, np.log10(d.n_labeled.values)) / (hi - lo)) if metric == "aulc" else d.acc.values[-1]
        return pd.Series(out)

    v = (per_seed(strat) - per_seed("random")).dropna().values
    if len(v) < 2:
        return pd.DataFrame([dict(primary=primary, n_seeds=len(v), note="not enough paired seeds")])
    lo_, hi_ = t_ci(v)
    sd = v.std(ddof=1)
    return pd.DataFrame([dict(primary=primary, n_seeds=len(v), mean_diff_pts=100 * v.mean(), ci95_lo_pts=100 * lo_, ci95_hi_pts=100 * hi_,
                              cohen_dz=v.mean() / sd if sd > 0 else np.nan,
                              ttest_p=stats.ttest_rel(v, np.zeros_like(v)).pvalue if sd > 0 else np.nan,
                              perm_p=exact_signflip_p(v), min_p=2.0 / 2 ** len(v))])


def sanity_checks(df, budgets):
    rows = []

    def add(name, ok, detail):
        rows.append(dict(check=name, status="PASS" if ok else "FAIL", detail=detail))

    add("label count equals budget (oracle audit)", bool((df.n_queried == df.n_labeled).all()), f"{len(df)} rows")
    b0 = df[df.n_labeled == budgets[0]]
    for ssl, d in b0.groupby("ssl"):
        spread = d.groupby("seed").acc.agg(lambda s: s.max() - s.min())
        add(f"all strategies identical at the first budget (ssl={ssl})", bool((spread < 1e-6).all()),
            f"max spread over strategies {spread.max():.2e} (non-zero means pairing or determinism is broken)")
    cells = df.groupby(["strategy", "ssl", "n_labeled"]).seed.nunique()
    add("same number of seeds in every cell", cells.nunique() == 1, f"seeds per cell: {sorted(cells.unique().tolist())}")
    add("no duplicate rows", not df.duplicated(["strategy", "ssl", "seed", "n_labeled"]).any(), "")
    if "cfg" in df:
        per = df.groupby("strategy").cfg.nunique()
        add("one training configuration per strategy", bool((per == 1).all()),
            "configs per strategy: " + ", ".join(f"{k}={v}" for k, v in per.items()))
    add("accuracy within [0, 1]", bool(df.acc.between(0, 1).all()), "")
    if "pool_frac" in df:
        mx = float(df.pool_frac.max())
        add("largest budget leaves selection freedom (<= 30% of pool)", mx <= 0.3,
            f"largest budget is {mx:.0%} of the label pool; above ~30% strategies converge by construction")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main analysis
def analyze_one(df, outdir, ref_budget_index, primary="", prereg="", cfg=""):
    os.makedirs(outdir, exist_ok=True)
    df = df.copy()
    df["run"] = df.apply(run_name, axis=1)
    excluded = 0
    if "cfg" in df and df.cfg.nunique() > 1:
        # Never compare strategies trained under different settings: analyse ONE configuration.
        keep = cfg or df.cfg.value_counts().idxmax()
        excluded = int((df.cfg != keep).sum())
        print(f"NOTE: the results contain {df.cfg.nunique()} training configurations; analysing cfg={keep} only "
              f"and excluding {excluded} rows from the others (pass --cfg to choose).", flush=True)
        df = df[df.cfg == keep]
    df = df.drop_duplicates(["run", "seed", "n_labeled"], keep="last")
    runs = sorted(df.run.unique(), key=lambda r: (r != "random", r))
    budgets = sorted(df.n_labeled.unique())

    sc = sanity_checks(df, budgets)
    if excluded:
        sc = pd.concat([sc, pd.DataFrame([dict(check="rows from other training configurations excluded", status="PASS",
                                               detail=f"{excluded} rows excluded so that every comparison uses one configuration")])], ignore_index=True)
    sc.to_csv(os.path.join(outdir, "sanity.csv"), index=False)
    print("sanity checks:")
    print(sc.to_string(index=False))

    def ci_lo(s):
        return t_ci(s)[0]

    def ci_hi(s):
        return t_ci(s)[1]

    agg = df.groupby(["run", "n_labeled"]).agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                                                acc_ci_lo=("acc", ci_lo), acc_ci_hi=("acc", ci_hi),
                                                f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                                                n_seeds=("seed", "nunique")).reset_index()
    if "pool_frac" in df:
        agg = agg.merge(df.groupby("n_labeled").pool_frac.first().reset_index(), on="n_labeled")
    agg.to_csv(os.path.join(outdir, "summary.csv"), index=False)

    # ---- learning curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in runs:
        d = agg[agg.run == r].sort_values("n_labeled")
        ax.plot(d.n_labeled, d.acc_mean, marker="o", ms=4, label=r, ls="--" if r.endswith("+ssl") else "-")
        ax.fill_between(d.n_labeled, d.acc_mean - d.acc_std.fillna(0), d.acc_mean + d.acc_std.fillna(0), alpha=0.12)
    ax.set_xscale("log")
    ax.set_xlabel("labeled nodes (log scale)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Learning curves (mean ± std over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "learning_curves.png"), dpi=160)
    plt.close(fig)

    # ---- paired gap to random, with t-based 95% CI, exact permutation p, Holm correction
    base = df[df.run == "random"].set_index(["seed", "n_labeled"]).acc
    rows = []
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in runs:
        if r == "random":
            continue
        d = df[df.run == r].set_index(["seed", "n_labeled"]).acc
        diff = (d - base).dropna().reset_index()
        diff.columns = ["seed", "n_labeled", "gap"]
        g = diff.groupby("n_labeled").gap.agg(["mean", "std", "count"]).reset_index()
        lo = np.array([t_ci(diff[diff.n_labeled == n].gap.values)[0] for n in g.n_labeled])
        hi = np.array([t_ci(diff[diff.n_labeled == n].gap.values)[1] for n in g.n_labeled])
        err = np.vstack([np.nan_to_num(g["mean"] - lo), np.nan_to_num(hi - g["mean"])])
        ax.errorbar(g.n_labeled, g["mean"], yerr=err, marker="o", ms=4, capsize=2, label=r, ls="--" if r.endswith("+ssl") else "-")
        for n, grp in diff.groupby("n_labeled"):
            v = grp.gap.values
            sd = v.std(ddof=1) if len(v) > 1 else np.nan
            t_p = stats.ttest_rel(v, np.zeros_like(v)).pvalue if len(v) > 1 and sd > 0 else np.nan
            w_p = stats.wilcoxon(v).pvalue if len(v) >= 5 and np.any(v != 0) else np.nan
            l_, h_ = t_ci(v)
            rows.append(dict(run=r, n_labeled=n, mean_gap=v.mean(), std_gap=sd, ci95_lo=l_, ci95_hi=h_,
                             cohen_dz=(v.mean() / sd) if sd and sd > 0 else np.nan, n_seeds=len(v),
                             ttest_p=t_p, perm_p=exact_signflip_p(v), wilcoxon_p=w_p, min_p=2.0 / 2 ** len(v)))
    ax.axhline(0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("labeled nodes (log scale)")
    ax.set_ylabel("accuracy minus random (same seed)")
    ax.set_title("Gain over random selection (95% CI over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "gap_to_random.png"), dpi=160)
    plt.close(fig)
    st = pd.DataFrame(rows)
    if len(st):
        st["holm_p"] = np.nan
        for n, idx in st.groupby("n_labeled").groups.items():
            st.loc[idx, "holm_p"] = holm(st.loc[idx, "ttest_p"].values)
        st["significant_holm_0.05"] = st.holm_p < 0.05
    st.to_csv(os.path.join(outdir, "stats.csv"), index=False)

    # ---- statistical power: what can this many seeds actually detect?
    pw = pd.DataFrame()
    if len(st):
        fin = st[st.n_labeled == budgets[-1]]
        m = max(len(fin), 1)
        rows_pw = []
        for r_ in fin.itertuples():
            sd = r_.std_gap
            rows_pw.append(dict(run=r_.run, n_labeled=r_.n_labeled, n_seeds=r_.n_seeds, sd_of_paired_gap=sd,
                                min_detectable_pts=100 * min_detectable(sd, r_.n_seeds, 0.05),
                                min_detectable_pts_bonferroni=100 * min_detectable(sd, r_.n_seeds, 0.05 / m),
                                seeds_for_1pt=seeds_needed(0.01 / sd, 0.05) if sd and sd > 0 else np.nan,
                                seeds_for_1pt_bonferroni=seeds_needed(0.01 / sd, 0.05 / m) if sd and sd > 0 else np.nan,
                                seeds_for_half_pt_bonferroni=seeds_needed(0.005 / sd, 0.05 / m) if sd and sd > 0 else np.nan,
                                comparisons=m))
        pw = pd.DataFrame(rows_pw)
        pw.to_csv(os.path.join(outdir, "power.csv"), index=False)
        print("\nstatistical power at the largest budget (80% power, two-sided; 'bonferroni' divides alpha by the number of comparisons):")
        print(pw.round(3).to_string(index=False))

    # ---- AULC (log axis), label savings versus random
    ref_n = budgets[ref_budget_index]
    rand = agg[agg.run == "random"].sort_values("n_labeled")
    target = rand[rand.n_labeled == ref_n].acc_mean.values[0]
    rn, ra = rand.n_labeled.values.astype(float), np.maximum.accumulate(rand.acc_mean.values)
    lo, hi = np.log10(budgets[0]), np.log10(budgets[-1])
    lines = []
    for r in runs:
        per_seed, per_seed_lin = [], []
        for s, d in df[df.run == r].groupby("seed"):
            d = d.sort_values("n_labeled")
            if len(d) == len(budgets):
                per_seed.append(np.trapezoid(d.acc.values, np.log10(d.n_labeled.values)) / (hi - lo))
                per_seed_lin.append(np.trapezoid(d.acc.values, d.n_labeled.values) / (budgets[-1] - budgets[0]))
        d = agg[agg.run == r].sort_values("n_labeled")
        n_match = first_reach(d.n_labeled.values, d.acc_mean.values, target)
        lines.append(dict(run=r, aulc_log_mean=np.mean(per_seed) if per_seed else np.nan,
                          aulc_log_std=np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan,
                          aulc_linear_mean=np.mean(per_seed_lin) if per_seed_lin else np.nan,
                          labels_to_match_random_at_ref=round(n_match) if not np.isnan(n_match) else "not reached",
                          savings_factor_at_ref=(ref_n / n_match) if not np.isnan(n_match) else np.nan))
    out = pd.DataFrame(lines)
    out.to_csv(os.path.join(outdir, "aulc_and_labels_needed.csv"), index=False)
    print(f"\nreference: random accuracy at {ref_n} labels = {target:.4f}; savings_factor = ref_n / labels needed (>1 beats random)")
    print(out.round(4).to_string(index=False))

    # ---- ranking across all (seed, budget) blocks, Friedman test
    piv = df[~df.run.str.endswith("+ssl")].pivot_table(index=["seed", "n_labeled"], columns="run", values="acc").dropna()
    rk = pd.DataFrame()
    if piv.shape[0] >= 3 and piv.shape[1] >= 3:
        ranks = piv.rank(axis=1, ascending=False)
        fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
        rk = ranks.mean().sort_values().rename("mean_rank").reset_index()
        rk["friedman_p"] = fr.pvalue
        rk["n_blocks"] = len(piv)
        rk.to_csv(os.path.join(outdir, "ranks.csv"), index=False)
        print(f"\nmean rank over {len(piv)} (seed, budget) blocks (1 = best), Friedman p = {fr.pvalue:.3g}")
        print(rk.round(3).to_string(index=False))
    else:
        pd.DataFrame().to_csv(os.path.join(outdir, "ranks.csv"), index=False)

    # ---- cost: selection time and training time, and accuracy versus total cost
    cst = df.groupby(["run", "seed"])[["select_time", "train_time"]].sum().groupby("run").mean()
    cst["total"] = cst.select_time + cst.train_time
    cst = cst.sort_values("total")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].barh(cst.index, cst.train_time, label="training")
    ax[0].barh(cst.index, cst.select_time, left=cst.train_time, label="selection")
    ax[0].set_xlabel("seconds per run (all budgets)")
    ax[0].set_title("Cost of choosing labels and training")
    ax[0].legend(fontsize=8)
    fin = agg[agg.n_labeled == budgets[-1]].set_index("run")
    for r in [r for r in cst.index if r in fin.index]:   # a run without the largest budget has no point to draw
        ax[1].scatter(cst.loc[r, "total"], fin.loc[r, "acc_mean"])
        ax[1].annotate(r, (cst.loc[r, "total"], fin.loc[r, "acc_mean"]), fontsize=7)
    ax[1].set_xlabel("total seconds per run")
    ax[1].set_ylabel(f"accuracy at {budgets[-1]} labels")
    ax[1].set_title("Accuracy versus compute")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "cost.png"), dpi=160)
    plt.close(fig)
    cst.reset_index().to_csv(os.path.join(outdir, "cost.csv"), index=False)
    # ---- the single pre-declared primary comparison
    prim = pd.DataFrame()
    if prereg and os.path.exists(prereg):
        rec = json.load(open(prereg))
        if primary and primary != rec["primary"]:
            print(f"NOTE: '{primary}' differs from the declared primary '{rec['primary']}'; the declared one is tested.")
        primary = rec["primary"]
    if primary:
        if primary.split(":")[0] not in set(df.run):
            print(f"primary comparison '{primary}': strategy not found in the results")
        else:
            prim = primary_test(df, primary, budgets)
            if prereg and os.path.exists(prereg):
                rec = json.load(open(prereg))
                prim["declared_at"] = rec["declared_at"]
                prim["declared_before_results"] = not rec["results_existed_at_declaration"]
                looks = 1 + len(rec.get("interim_looks", []))
                if looks > 1 and "ttest_p" in prim:
                    # Bonferroni over the looks: conservative, valid whatever the looks had in common
                    prim["looks"] = looks
                    prim["ttest_p_adj_looks"] = np.minimum(1.0, prim["ttest_p"] * looks)
                    prim["perm_p_adj_looks"] = np.minimum(1.0, prim["perm_p"] * looks)
                    print(f"NOTE: the primary comparison was looked at {looks - 1} time(s) before this analysis "
                          f"({'; '.join(l['note'] for l in rec['interim_looks'])}); p-values adjusted for {looks} looks are "
                          "in ttest_p_adj_looks and perm_p_adj_looks.")
            prim.to_csv(os.path.join(outdir, "primary.csv"), index=False)
            print("\nPRIMARY comparison (declared in advance, no multiplicity correction):")
            print(prim.round(4).to_string(index=False))
    print("wrote figures to", outdir)
    return dict(summary=agg, stats=st, aulc=out, ranks=rk, sanity=sc, cost=cst, power=pw, primary=prim)


if __name__ == "__main__":
    main()
