<div align="center">

# Label-Efficient Node Classification under Distribution Shift

**Active learning, pseudo-labeling and explanation fidelity on ogbn-arxiv and ogbn-products**

![Python](https://img.shields.io/badge/Python-3.13-00274C?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-00274C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.8-00274C)
[![tests](https://github.com/Nabonita-Das/Cs_581_final_project/actions/workflows/tests.yml/badge.svg)](https://github.com/Nabonita-Das/Cs_581_final_project/actions/workflows/tests.yml)
![Tests](https://img.shields.io/badge/tests-144-2E8B57)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nabonita-Das/Cs_581_final_project/blob/main/notebooks/run_on_colab_T4_gpu.ipynb)
![Datasets](https://img.shields.io/badge/OGB-arxiv_%7C_products-FFCB05)
![Course](https://img.shields.io/badge/CIS_581-UM--Dearborn_Fall_2026-FFCB05)

CIS 581 Computational Learning · Final Project · Fall 2026<br>
Department of Computer and Information Science, University of Michigan–Dearborn<br>
Instructor: Dr. Srijita Das

**Nabonita Das** (primary author, UMID 35226076) · **Masood Hadi** (UMID 36874675)

[📄 Final report](report/Final_Report.pdf) · [📊 Final presentation](presentation/Final_Presentation.pdf) · [📓 Notebooks](notebooks/) · [📈 Results](results/) · [🧪 Tests](tests/)

<img src="docs/images/learning_curves.png" width="95%" alt="Learning curves on ogbn-arxiv and ogbn-products">

</div>

---

## At a glance

| | ogbn-arxiv | ogbn-products |
|---|:---:|:---:|
| **Margin vs random (AULC, primary test)** | **+1.42** pts · 95% CI [0.95, 1.90] · p < 0.001 | **+2.06** pts · 95% CI [1.69, 2.43] · p = 0.002 |
| **Labels saved by margin sampling** | **1.76×** fewer | **1.68×** fewer |
| **Correct & Smooth gain** | +2.7 to +4.8 pts | +4.2 to +6.3 pts |
| **Best AULC run** | shift-margin + pseudo-labels (60.95%) | margin + pseudo-labels (65.08%) |
| **Explanations** | occlusion / integrated gradients ≈ 4× random edges; GNNExplainer ≈ random | – |

> **In one sentence:** choosing labels by margin uncertainty reaches the same accuracy as random labeling with about
> 40% fewer labels on both graphs, Correct & Smooth adds 3–6 points for free, and integrated gradients (not
> GNNExplainer) gives faithful, stable edge explanations.

---

## Contents

1. [Overview](#overview)
2. [Research questions and hypotheses](#research-questions-and-hypotheses)
3. [Datasets](#datasets)
4. [Methods](#methods)
5. [Evaluation protocol](#evaluation-protocol)
6. [Results](#results)
7. [Repository structure](#repository-structure)
8. [How to run](#how-to-run)
9. [Reproducibility](#reproducibility)
10. [Limitations](#limitations)
11. [Citation](#citation)
12. [Individual contributions](#individual-contributions)
13. [Generative AI disclosure](#generative-ai-disclosure)

---

## Overview

On large graphs, labels are expensive, and the nodes that can be labeled are rarely a random sample of the nodes on
which a model is used. In **ogbn-products** the label pool contains only the 8% best-selling products while accuracy
is measured on the 90% long tail; in **ogbn-arxiv** labels come from papers up to 2017 and the test set from 2019
onwards. This project asks how far a small label budget goes under such a distribution shift.

We compare **eleven active-learning strategies** (including a shift-aware margin strategy of our own) with random
selection, measure what **class-balanced pseudo-labeling** and **Correct & Smooth** add, and test whether **GNN
explanations** are faithful and stable. All comparisons are paired by seed, multiple tests are Holm-corrected, and one
primary comparison was declared in advance.

**Main findings**

- **Margin sampling beats random selection on both datasets:** +1.42 points of area under the learning curve on
  ogbn-arxiv (95% CI [0.95, 1.90], 6 seeds, p < 0.001) and +2.06 on ogbn-products (CI [1.69, 2.43], 3 seeds),
  reaching random selection's accuracy with **1.7 to 1.8 times fewer labels**.
- **Shift-aware margin** ranks first on ogbn-arxiv but is not better than plain margin; on ogbn-products it is worse.
- **Correct & Smooth** adds 2.7 to 6.3 points at every budget. It overlaps with active learning on ogbn-arxiv but
  complements it on ogbn-products.
- **Occlusion and gradient-based explanations** are three to four times as necessary as random edges, whereas
  **GNNExplainer** is barely better than random and changes with the training seed.

### Pipeline at a glance

```mermaid
flowchart LR
    A[(OGB graph<br/>pool · validation · test)] --> B[SIGN features<br/>X, ÂX, Â²X]
    B --> C{{Selection strategy<br/>11 strategies + random}}
    C -->|query| D[Audited oracle<br/>pool only, no repeats]
    D --> E[Labeled set L_t]
    E --> F[Train from scratch<br/>SIGN / GraphSAGE / MLP]
    F -->|scores, embeddings| C
    F --> G[Pseudo-labels<br/>class-balanced]
    G --> F
    F --> H[Correct & Smooth]
    H --> I[Evaluate on shifted test set]
    I --> J[Statistics<br/>paired CI · Holm · permutation · power]
    F --> K[Explanations<br/>GNNExplainer · IG · saliency · occlusion]
    J --> L[[Report · slides · LaTeX tables]]
    K --> L
```

---

## Research questions and hypotheses

| | Question |
|---|---|
| **RQ1** | How does test accuracy grow with the number of labeled nodes? |
| **RQ2** | Does active selection beat random selection, and do diversity-, graph-, budget- or shift-aware strategies beat plain uncertainty sampling? |
| **RQ3** | Do pseudo-labeling and label propagation add to active learning, or do they fix the same errors? |
| **RQ4** | Are GNN explanations faithful and stable, and does the label-selection strategy change them? |

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| **H1** (primary, declared before the runs) | Margin sampling achieves a higher AULC than random selection | **Supported** | arxiv +1.42 (p < 0.001); products +2.06 (p = 0.002) |
| **H2** | Shift-aware margin beats plain margin when pool and test differ | **Not supported** | arxiv +0.18 (p = 0.37); products −2.26 (p = 0.007) |
| **H3** | Correct & Smooth adds accuracy at every budget and overlaps with active learning | **Partly** | helps everywhere; overlaps on arxiv, complements on products |
| **H4** | Gradient-based explanations are more faithful than GNNExplainer | **Supported** | gradients and occlusion ≈ 4× random; GNNExplainer near random |

---

## Datasets

| | ogbn-arxiv | ogbn-products |
|---|---|---|
| Nodes | 169,343 | 2,449,029 |
| Edges (undirected) | 1,157,799 | 61,859,140 |
| Classes | 40 | 47 |
| Label pool | 90,941 (53.7%) | 196,615 (8.0%) |
| Test set | 48,603 | 2,213,091 |
| Split criterion | publication year | sales rank |
| Edge homophily | 0.65 | 0.81 |
| Class-prior shift (total variation) | 0.35 | 0.16 |
| Pool-vs-test domain AUC | 0.80 | 0.78 |
| Median degree, pool / test | 5 / 9 | 113 / 21 |
| Classes absent from pool | 0 | 5 |

Both datasets come from the [Open Graph Benchmark](https://ogb.stanford.edu/) and are downloaded automatically on
first use. Label budgets: ogbn-arxiv 455 → 9,094 labels (0.5% to 10% of the pool); ogbn-products 500 → 20,000.

---

## Methods

**Models.** The main model is a SIGN-style network: an MLP (256 hidden units) on `[X, ÂX, Â²X]`. GraphSAGE and a
plain MLP serve as second and reference models; a two-layer GCN is used for explanations. Models are retrained from
scratch after every purchase with a fixed recipe, and no validation labels are used for tuning.

**Selection strategies.**

| Family | Strategies |
|---|---|
| Baseline | random |
| Uncertainty | entropy, margin, BALD |
| Diversity | core-set, BADGE |
| Graph structure | degree, AGE |
| Class balance | balanced entropy |
| Budget-aware | TypiClust, switch (TypiClust, then margin) |
| Shift-aware | **shift-margin (ours)** |

Shift-margin weights margin uncertainty by the odds that a pool node resembles the test distribution:

```
s(v) = (1 − p₁(v) + p₂(v)) · clip( q(v) / (1 − q(v)), 0.05, 20 )
```

where `q(v)` is a logistic regression trained on features alone to separate pool nodes from test nodes.

**Semi-supervised components.** Class-balanced pseudo-labels (capped per class at 2× that class's bought labels) and
Correct & Smooth (propagate residual errors, then smooth; bought labels only, α = 0.8).

**Explanations.** GNNExplainer, saliency, integrated gradients and leave-one-edge-out occlusion, compared with random
edges and the node's own edges. We measure necessity and sufficiency of the top-5 edges under two protocols (removing
edges, masking messages) and stability across training seeds and budgets.

---

## Evaluation protocol

- **Paired design:** within a seed every strategy starts from the same random label set and training seeds.
- **Per budget:** paired gain over random, 95% t-interval, Cohen's d_z, paired t-test and exact sign-flip permutation
  test, with Holm correction across strategies; Friedman rank test across (seed, budget) blocks.
- **Power analysis:** the smallest detectable gain is reported, so a non-significant result is not read as "no
  effect".
- **Primary comparison:** margin vs random AULC, declared before the first run. It was looked at once after three
  seeds (milestone, p = 0.059); three seeds were added, and p-values adjusted for the two looks are reported.
- **Integrity checks** (all 8 passed on both datasets): bought labels equal the budget, identical first budget across
  strategies, equal seeds per cell, no duplicate rows, one configuration per analysis, room to select at the largest
  budget.
- **Gate 1:** every model is trained on all pool labels and compared with the published OGB leaderboard.

| Gate 1 | Published | Ours | |
|---|---|---|---|
| ogbn-arxiv MLP | 55.50% | 55.93% | pass |
| ogbn-arxiv SIGN (vs GCN) | 71.74% | 70.15% | – |
| ogbn-arxiv GraphSAGE | 71.49% | 69.16% | below |
| ogbn-products MLP | 61.06% | 61.27% | pass |
| ogbn-products SIGN | 80.52% | 74.47% | below |

---

## Results

### RQ1: accuracy versus label budget (test accuracy, %)

See the learning curves at the top of this page.

| ogbn-arxiv | 455 | 909 | 1,819 | 4,547 | 9,094 |
|---|---|---|---|---|---|
| random | 52.85 | 56.58 | 58.80 | 61.98 | 64.81 |
| margin | 52.85 | 57.23 | 60.54 | 64.29 | 66.42 |
| shift-margin | 52.85 | 57.10 | 61.03 | 64.50 | 66.62 |
| random + C&S | 56.99 | 60.76 | 62.76 | 65.44 | 68.29 |
| all 90,941 pool labels | | | | | 70.15 |

| ogbn-products | 500 | 2,000 | 5,000 | 20,000 |
|---|---|---|---|---|
| random | 53.88 | 61.05 | 64.81 | 69.41 |
| margin | 53.88 | 62.58 | 67.75 | 72.97 |
| margin + pseudo-labels | 54.16 | 62.90 | 68.54 | 73.86 |
| shift-margin | 53.88 | 57.76 | 65.40 | 72.82 |
| all 196,615 pool labels | | | | 74.47 |

### RQ2: area under the learning curve and label savings

| ogbn-arxiv run | AULC (%) | Savings | | ogbn-products run | AULC (%) | Savings |
|---|---|---|---|---|---|---|
| shift-margin + PL | 60.95 | 2.01× | | margin + PL | 65.08 | 1.83× |
| shift-margin | 60.75 | 1.94× | | margin | 64.51 | 1.68× |
| margin + PL | 60.70 | 1.84× | | random + PL | 63.02 | 1.12× |
| margin | 60.57 | 1.76× | | shift-margin + PL | 62.51 | 1.13× |
| BADGE | 60.29 | 1.62× | | random | 62.45 | 1.00× |
| BALD | 60.11 | 1.60× | | shift-margin | 62.25 | 1.07× |
| entropy | 59.85 | 1.45× | | | | |
| random | 59.15 | 1.00× | | | | |
| TypiClust | 58.47 | 0.95× | | | | |
| AGE | 57.00 | 0.72× | | | | |
| degree | 53.66 | – | | | | |

At 9,094 ogbn-arxiv labels, shift-margin (+1.81), BADGE (+1.74), BALD (+1.68) and margin (+1.61) beat random after
Holm correction; degree selection is significantly worse (−4.34).

<p align="center"><img src="docs/images/strategy_gains.png" width="75%" alt="Gain over random per strategy with 95% confidence intervals"></p>

### RQ3: Correct & Smooth at the largest budget (points)

<p align="center"><img src="docs/images/correct_and_smooth.png" width="65%" alt="Correct and Smooth interaction with active learning"></p>


| | Gain over random, raw | Gain over random, after C&S | Interaction |
|---|---|---|---|
| arxiv margin | 1.61 | 0.94 | −0.67 |
| arxiv shift-margin | 1.81 | 0.99 | −0.82 |
| products margin | 3.56 | 4.61 | +1.05 |
| products shift-margin | 3.41 | 4.06 | +0.66 |

### RQ4: explanation fidelity (ogbn-arxiv, 2,244 explained predictions)

<p align="center"><img src="docs/images/explanations.png" width="75%" alt="Explanation necessity per method"></p>


| Method | Necessity (remove) | Necessity (mask) | Sufficiency | Stability across seeds |
|---|---|---|---|---|
| occlusion | 0.741 | 0.772 | 0.869 | 3.6× chance |
| integrated gradients | 0.675 | 0.673 | 0.857 | 4.7× chance |
| saliency | 0.667 | 0.726 | 0.818 | – |
| edges at the node | 0.453 | 0.552 | 0.609 | – |
| GNNExplainer | 0.216 | 0.232 | 0.434 | 1.2× chance |
| random edges | 0.173 | 0.184 | 0.432 | 1.0× |

### Presentation

<p align="center"><img src="docs/images/slides_gallery.png" width="95%" alt="Selected slides from the final presentation"></p>

The full write-up is in [`report/Final_Report.pdf`](report/Final_Report.pdf) (5 pages, course template) and the 10 slides in
[`presentation/Final_Presentation.pptx`](presentation/Final_Presentation.pptx) (PDF: [`Final_Presentation.pdf`](presentation/Final_Presentation.pdf)).

---

## Repository structure

```
Cs_581_final_project/
├── README.md
├── CITATION.cff               citation metadata ("Cite this repository")
├── Makefile                   install / test / arxiv / products / analyze
├── requirements.txt
├── .github/workflows/         continuous integration: runs the 144 tests on every push
├── src/                      project code (data, selection, training, pseudo-labels, C&S, explanations, statistics, reports)
├── tests/                    144 automated tests (unit, end-to-end, statistical, mutation)
├── notebooks/
│   ├── label_efficient_learning_final_run_with_outputs.ipynb   final run, all outputs
│   ├── second_machine_rerun_windows_cpu_with_outputs.ipynb    arxiv re-run on a second machine (+1.39 [0.87, 1.92])
│   ├── run_on_colab_T4_gpu.ipynb                               Google Colab (T4 GPU)
│   ├── run_on_windows_cpu.ipynb                                Windows + VS Code (CPU)
│   └── run_on_mac_cpu.ipynb                                    Mac + VS Code (CPU)
├── results/
│   ├── ogbn-arxiv/           raw results, statistics, figures, explanations, REPORT.md / .html, LaTeX tables
│   ├── ogbn-products/        same for ogbn-products
│   ├── environment.json      software and hardware of each run
│   └── tests_summary.json
├── report/
│   ├── Final_Report.pdf      final report (course template, 7 sections, 11 pt)
│   └── overleaf_source/      LaTeX source
├── presentation/             final presentation (10 slides, PowerPoint and PDF, speaker notes) and Q&A practice sheet
├── milestone/                milestone slides, milestone paper and its LaTeX source
└── proposal/                 project proposal slides
```

| Module | Purpose |
|---|---|
| `src/data.py` | OGB / Planetoid / synthetic loading, splits, SIGN feature propagation, caching |
| `src/select.py` | all selection strategies and the audited label oracle |
| `src/learners.py` | SIGN-style network, GraphSAGE, MLP training |
| `src/run.py` | active-learning loop and command-line entry point |
| `src/pseudo.py` | class-balanced and threshold pseudo-labeling |
| `src/cs.py` | Correct & Smooth |
| `src/explain.py` | GNNExplainer, saliency, integrated gradients, occlusion, fidelity and stability |
| `src/analyze.py` | AULC, paired statistics, Holm, permutation tests, power, Friedman, primary comparison |
| `src/baseline.py` | Gate 1 all-label baselines vs the OGB leaderboard |
| `src/deep.py`, `src/extras.py` | diagnostics: calibration, pseudo-label grid, per-class, transfer, robustness, curve fits |
| `src/report.py`, `src/latex.py` | REPORT.md / .html and LaTeX tables from the result files |

---

## How to run

### Quick start

```bash
git clone https://github.com/Nabonita-Das/Cs_581_final_project.git
cd Cs_581_final_project
make install      # CPU PyTorch + requirements
make test         # 144 tests, about 2 minutes
make arxiv        # main ogbn-arxiv grid (about 2.5 h on a laptop CPU)
```

Or run everything in the browser: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nabonita-Das/Cs_581_final_project/blob/main/notebooks/run_on_colab_T4_gpu.ipynb)

**Option 1: notebooks (recommended).** Open a notebook in `notebooks/` that matches your machine and run all cells.
Each notebook writes the code to `src/` and `tests/`, runs the 144 tests, runs the experiments and writes everything
to `results/`. Finished steps are skipped when a notebook is run again, so a stopped run can be resumed.

| Notebook | Hardware | Approximate time |
|---|---|---|
| `run_on_colab_T4_gpu.ipynb` | Google Colab, T4 GPU | a few hours |
| `run_on_mac_cpu.ipynb` | Mac (Apple silicon or Intel), 16 GB RAM | about 2.5 hours for ogbn-arxiv |
| `run_on_windows_cpu.ipynb` | Windows, 16 GB RAM | several hours |

ogbn-products needs about 10 GB of free RAM, or a GPU.

**Option 2: command line.**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q            # 144 tests
python -m src.run --dataset ogbn-arxiv --budgets p0.005,p0.01,p0.02,p0.05,p0.1 \
    --strategies random,entropy,margin,coreset,degree,shift_margin --ssl none,pseudo \
    --seeds 0,1,2,3,4,5 --max_batch 2000 --out results/ogbn-arxiv/results.csv
```

Budgets written as `p0.05` are fractions of the label pool; plain numbers are absolute label counts.

---

## Reproducibility

- Every result row records a hash of the training configuration; analyses refuse to mix configurations.
- `results/environment.json` records the software versions and hardware of each run: the ogbn-arxiv grid ran on a
  10-core laptop CPU (about 2.5 hours), the ogbn-products study on a workstation GPU (about 13 minutes).
- The primary comparison and its interim look are recorded in `results/*/preregistration.json`.
- The ogbn-arxiv grid was also rerun on a second machine (Windows laptop): margin vs random +1.39 [0.87, 1.92]; the notebook with all outputs is [`notebooks/second_machine_rerun_windows_cpu_with_outputs.ipynb`](notebooks/second_machine_rerun_windows_cpu_with_outputs.ipynb).

---

## Limitations

- Three seeds were added to the primary comparison after an inconclusive milestone result; adjusted p-values are
  reported (t-test stays significant, exact test 0.062).
- ogbn-products uses 3 seeds and 3 strategies, so exact permutation tests cannot reach p < 0.05.
- Our untuned SIGN is 6 points below the products leaderboard, and GraphSAGE 2.3 points below on ogbn-arxiv.
- Correct & Smooth and pseudo-label settings are fixed rather than tuned; explanations cover one dataset and a GCN of
  modest accuracy.

---

## Citation

GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX. BibTeX:

```bibtex
@misc{das2026labelefficient,
  title  = {Label-Efficient Node Classification under Distribution Shift:
            Active Learning, Pseudo-Labeling and Explanation Fidelity on Open Graph Benchmarks},
  author = {Das, Nabonita and Hadi, Masood},
  year   = {2026},
  note   = {CIS 581 Computational Learning, University of Michigan--Dearborn}
}
```

## Individual contributions

- **Nabonita Das** (project lead, majority of the work): chose the topic, datasets and research questions; designed the
  experimental protocol, hypotheses and statistical analysis; implemented and tested the pipeline; ran every experiment
  (lab GPU, Mac, Colab); analysed and verified all results; wrote the report, built the presentation and this repository.
- **Masood Hadi**: helped with the literature review on active learning, checked result tables, proofread the report and
  helped rehearse the presentation.

## Generative AI disclosure

As required by the CIS 481/581 Generative AI policy:

- **AI tool used:** Claude (Anthropic).
- **Purpose:** debugging and code suggestions for the Python pipeline and unit tests, suggestions for statistical
  checks, adapting the notebooks to Colab, Mac and Windows, figure code, and organising and editing the wording of the
  report, slides and this README.
- **Independent work:** we chose the problem, datasets, research questions and hypotheses, designed the experiments,
  ran all experiments ourselves (university lab GPU, personal laptops and Colab), interpreted the results and wrote the
  conclusions.
- **Verification:** code review, 144 automated tests (including mutation tests, run by CI on every push), comparison
  with published OGB accuracies (Gate 1), eight integrity checks on every result file, and a re-run on a second
  machine. Every reported number is read from the result files in [`results/`](results/).

## Acknowledgment

We thank Dr. Srijita Das for her guidance in CIS 581 Computational Learning at the University of Michigan–Dearborn.
