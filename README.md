<<<<<<< HEAD
# Coupled Rollout Admission and Resource Allocation for Asynchronous RL

A CPU-only discrete-event simulator for evaluating a joint controller that adapts:

- **Rollout admission:** an outstanding-trajectory window (`W`), and
- **Resource allocation:** an eight-worker split between rollout generation (`R`) and training (`T = 8 - R`).

The controller predicts accepted training throughput, policy-version staleness, and migration overhead. It searches admission windows from 1 to 16 and feasible one-worker reallocations using a freshness-aware heuristic score. The training policy version advances after every four accepted completions; trajectories exceeding four versions of lag are rejected.

**Scope:** All results are simulated, not measured on GPUs or a deployed LLM. The mixed-stage workload uses synthetic generation/training costs. Repeated seeds rotate the same 72-job Lab 3 input, rather than sampling independent production traces.

## Experiments

Both workloads use eight workers and seeds 2026–2035:

| Workload | Description | Warm-up | Measurement |
| --- | --- | ---: | ---: |
| Original alternating | 160-second phases; rollout scales 0.45× / 5.0×; 95 ms training | 320 s | 640 s |
| Mixed-stage | 120-second phases; rollout scales 4.5× / 0.42×; training 90 / 240 ms | 240 s | 480 s |

Main comparison: original Lab 3 **fixed-split policies** (`2R/6T`, `4R/4T`, `6R/2T`, no admission cap) versus the **coupled planner** (starts at `4R/4T`, `W=8`, freshness weight `1.4`). Static behavior is reproduced in the same extended simulator; it is not the unmodified Lab 3 executable.

Ablations use the same coupled estimator and objective: **admission only** fixes `4R/4T`, while **allocation only** fixes `W=8`.

## Run

Requires **Python 3.10+**. The simulator and benchmark scripts use only the Python standard library.

From the repository root:

```bash
# Quick one-seed checks (saved separately)
python run_baselines_vs_controller.py --smoke
python run_isolated_ablations.py --smoke

# Full evaluations (10 matched seed rotations)
python run_baselines_vs_controller.py
python run_isolated_ablations.py

# Resume an interrupted main comparison
python run_baselines_vs_controller.py --resume

# Relevant automated tests
cd simulator
python -m unittest -q test_project2 test_saturated test_freshness_joint benchmark.test_practical_benchmark
```

Main results are written to `evaluation/baseline_vs_coupled_runs.csv` and `evaluation/baseline_vs_coupled_summary.csv`. Ablations are written to `evaluation/isolated_ablation_runs.csv` (and the precomputed summary is `isolated_ablation_summary.csv`). Smoke tests produce separate `*_smoke.csv` files.

## Results

Ten-rotation averages (higher accepted throughput and lower policy-version age are better):

| Workload | Static throughput-best | Coupled accepted throughput | Mean accepted policy age (static → coupled) |
| --- | ---: | ---: | ---: |
| Original alternating | 23.83 trajectories/s (`4R/4T`) | **25.71 trajectories/s** | 3.625 → **0.778** versions |
| Mixed-stage | 14.07 trajectories/s (`2R/6T`) | **15.29 trajectories/s** | 3.562 → **0.603** versions |

These static baselines are limited to the three prescribed Lab 3 worker splits; they do not cover all possible static allocations. For the mixed-stage workload, the coupled planner outperforms the two action-restricted ablations in both accepted throughput and freshness. On the original alternating workload, allocation-only achieves nearly identical throughput and slightly higher throughput than the coupled planner, while the coupled planner has lower mean policy age.

## Repository layout

```text
run_baselines_vs_controller.py    Main static-versus-coupled evaluation
run_isolated_ablations.py         Admission-only and allocation-only evaluation
simulator/                        Simulation core, benchmark scenario, tests, 72-job input
evaluation/                       Reproducible results (per seed and summary)
figures/                          Three report figures
report/Project2_Report.pdf        Project report
```

The report contains experimental methodology, controller equations, and additional discussion of limitations. The scripts do not require the PDF or figure files to run.
=======
# CDA5106-Coupled-RL-Scheduler
>>>>>>> ea8910d2b6bb43ec061857bc313353f8082aab59
