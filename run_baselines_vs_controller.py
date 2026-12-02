"""Reproduce Figure 1 / Section 4 benchmark metrics from the final Project 2 report.

Evaluates the three original Lab 3 *fixed split policies* (2R/6T, 4R/4T,
6R/2T) and the final coupled controller (initially 4R/4T, W=8,
lambda=1.4) using the SAME extended CPU-only simulator.

Workloads:
    original_alternating : two 160-s phases at rollout scalings 0.45x/5.0x;
                           train_ms=95, 320-s warm-up + 640-s measurement.
    mixed_stage          : 120-s phases with rollout and trainer cost changes;
                           240-s warm-up + 480-s measurement.

No future service times or phase boundaries are provided to the controller.
The original Lab 3 executable itself does NOT implement these synthetic
phased/saturated workloads. We replicate its fixed scheduling policy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SIM_DIR = ROOT / 'simulator'
BENCH_DIR = SIM_DIR / 'benchmark'
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(BENCH_DIR))

from controllers import Settings
from saturated_sim import simulate_saturated
from run_practical_benchmark import run_one

STATIC_SPLITS = (2, 4, 6)
SEEDS = range(2026, 2036)
WORKLOADS = ('original_alternating', 'mixed_stage')
METRICS = (
    'accepted_per_s',
    'mean_lag_accepted',
    'accepted_lag_le1_pct',
    'p95_lag_accepted',
    'p95_queue_wait_s',
    'p95_launch_to_train_s',
    'wasted_rollout_pct',
    'migration_count',
)


def evaluate(workload: str, mode: str, seed: int, rollout_workers: int, cfg: dict) -> dict:
    if workload == 'original_alternating':
        settings = Settings(freshness_weight=1.4)
        return simulate_saturated(
            mode,
            seed=seed,
            rollout_workers=rollout_workers,
            settings=settings,
            phase_ms=160_000,
            regime='alternating',
            fast_scale=0.45,
            slow_scale=5.0,
            warmup_ms=320_000,
            measure_ms=640_000,
        )
    if workload == 'mixed_stage':
        result, _ = run_one(
            cfg,
            mode,
            seed,
            r=rollout_workers,
            cap=None,
            weight=1.4 if mode == 'freshness_joint' else None,
            timeline=False,
        )
        return result
    raise ValueError(f'Unknown workload: {workload}')


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true', help='Run only seed 2026; saves *smoke* CSVs separately')
    p.add_argument('--workload', choices=(*WORKLOADS, 'both'), default='both', help='Workload(s) to evaluate')
    p.add_argument('--resume', action='store_true', help='Resume a previous interrupted full run from its checkpoint')
    args = p.parse_args()

    workloads = WORKLOADS if args.workload == 'both' else (args.workload,)
    seeds = [2026] if args.smoke else list(SEEDS)
    cfg = json.loads((BENCH_DIR / 'practical_rl_phases.json').read_text())
    print('Reproducing Lab 3 fixed policies vs. coupled controller in the extended simulator.')
    print('Static splits have NO admission cap, and the controller starts at 4R/4T with W=8.')
    print('This is a CPU discrete-event simulation, not GPU execution.\n', flush=True)

    suffix = ('_smoke' if args.smoke else '') + ('' if args.workload == 'both' else '_' + args.workload)
    output_dir = ROOT / 'evaluation'
    runs_path = output_dir / f'baseline_vs_coupled_runs{suffix}.csv'
    summary_path = output_dir / f'baseline_vs_coupled_summary{suffix}.csv'
    checkpoint_path = output_dir / f'baseline_vs_coupled_inprogress{suffix}.csv'
    rows: list[dict] = []
    if args.resume and checkpoint_path.exists():
        with checkpoint_path.open(newline='') as f:
            for row in csv.DictReader(f):
                row['seed'] = int(row['seed'])
                row['initial_rollout_workers'] = int(row['initial_rollout_workers'])
                for metric in METRICS:
                    row[metric] = float(row[metric])
                rows.append(row)
        print(f'Resuming from {len(rows)} completed evaluations in {checkpoint_path.relative_to(ROOT)}', flush=True)
    seen = {(row['workload'], row['policy'], row['seed']) for row in rows}
    for workload in workloads:
        configs = [(f'Static {r}R/{8-r}T', 'static', r) for r in STATIC_SPLITS]
        configs.append(('Coupled planner', 'freshness_joint', 4))
        for label, mode, r in configs:
            for seed in seeds:
                if (workload, label, seed) in seen:
                    continue
                result = evaluate(workload, mode, seed, r, cfg)
                row = {
                    'workload': workload,
                    'policy': label,
                    'seed': seed,
                    'initial_rollout_workers': r,
                    **{key: result[key] for key in METRICS},
                }
                rows.append(row)
                write_csv(checkpoint_path, rows)  # recover interrupted full runs with --resume
                print(f'{workload:<21} {label:<16} seed={seed}  '
                      f'accepted={row["accepted_per_s"]:8.5f}/s  '
                      f'mean_age={row["mean_lag_accepted"]:7.5f}', flush=True)

    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_group[(row['workload'], row['policy'])].append(row)

    summaries = []
    for workload in workloads:
        for label in (*[f'Static {r}R/{8-r}T' for r in STATIC_SPLITS], 'Coupled planner'):
            group = by_group[(workload, label)]
            summaries.append({
                'workload': workload,
                'policy': label,
                'n_rotations': len(group),
                'accepted_throughput_traj_per_s': mean(x['accepted_per_s'] for x in group),
                'mean_accepted_policy_age_versions': mean(x['mean_lag_accepted'] for x in group),
                'accepted_lag_le1_pct': mean(x['accepted_lag_le1_pct'] for x in group),
                'mean_per_run_p95_lag_versions': mean(x['p95_lag_accepted'] for x in group),
                'mean_per_run_p95_queue_wait_s': mean(x['p95_queue_wait_s'] for x in group),
                'mean_per_run_p95_launch_to_check_s': mean(x['p95_launch_to_train_s'] for x in group),
                'mean_worker_migrations': mean(x['migration_count'] for x in group),
                'p95_lag_le1_rotation_count': sum(x['p95_lag_accepted'] <= 1.0 for x in group),
            })

    write_csv(runs_path, rows)
    write_csv(summary_path, summaries)
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print('\nResults summary (unrounded):', flush=True)
    for s in summaries:
        print(f'{s["workload"]:<21} {s["policy"]:<16} '
              f'accepted={s["accepted_throughput_traj_per_s"]:8.5f} traj/s  '
              f'age={s["mean_accepted_policy_age_versions"]:8.5f} versions  '
              f'lag<=1={s["accepted_lag_le1_pct"]:7.3f}%')
    print(f'\nSaved per-run results: {runs_path.relative_to(ROOT)}')
    print(f'Saved mean summaries: {summary_path.relative_to(ROOT)}')
    print('The report rounds these to two or three decimal places.')


if __name__ == '__main__':
    main()
