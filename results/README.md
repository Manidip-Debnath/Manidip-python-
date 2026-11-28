# Results

One folder per dataset, produced by the final run.

| File or folder | Contents |
|---|---|
| `results.csv` | one row per (strategy, pseudo-labels, seed, budget): accuracy, macro-F1, timing, configuration hash |
| `baselines*.csv` | Gate 1: models trained on all pool labels vs the OGB leaderboard |
| `figures/` | learning curves, gains over random, statistics (`stats.csv`, `primary.csv`, `ranks.csv`, `power.csv`), Correct & Smooth, diagnostics |
| `explain/` (arxiv) | explanation fidelity and stability per node and summarised |
| `figures_sage/`, `figures_switch/` (arxiv) | GraphSAGE as the selecting model; the TypiClust-then-margin switch study |
| `results_shift.csv`, `results_robust.csv`, `results_sage.csv`, `results_switch.csv` (arxiv) | extra studies |
| `preregistration.json` | the pre-declared primary comparison and the recorded interim look |
| `REPORT.md`, `REPORT.html` | automatically generated summary of every analysis |
| `latex/` | ready-to-use LaTeX tables and number macros |
| `environment.json` | software versions and hardware of each run |
| `tests_summary.json` | test-suite result (144 passed) |
