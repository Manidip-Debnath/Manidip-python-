# Notebooks

| Notebook | Use it for |
|---|---|
| [`label_efficient_learning_final_run_with_outputs.ipynb`](label_efficient_learning_final_run_with_outputs.ipynb) | The final run with every output: tests, ogbn-arxiv (6 seeds), extra studies and the ogbn-products study |
| [`run_on_colab_T4_gpu.ipynb`](run_on_colab_T4_gpu.ipynb) | Google Colab with a T4 GPU (results saved to Google Drive) |
| [`run_on_mac_cpu.ipynb`](run_on_mac_cpu.ipynb) | Mac (Apple silicon or Intel) with VS Code |
| [`run_on_windows_cpu.ipynb`](run_on_windows_cpu.ipynb) | Windows with VS Code |

Each notebook writes the project code to `src/` and `tests/`, runs the 144 tests, runs the experiments and writes
everything to `results/`. Finished steps are skipped on a second run, so a stopped run can be resumed.

`second_machine_rerun_windows_cpu_with_outputs.ipynb`: the ogbn-arxiv grid re-run on a second machine (Windows laptop, CPU), kept as reproducibility evidence. Primary result: margin vs random +1.39 AULC points, 95% CI [0.87, 1.92], 6/6 seeds.
