"""Matched v2 ablations; use frozen v2 lambda=1.4 and initial R=4, W=8.
Admission-only: optimize W while holding R=4.
Allocation-only: optimize R while holding W=8.
"""
import sys, csv, json, argparse
from pathlib import Path
from dataclasses import replace
ROOT=Path(__file__).parent
sys.path.insert(0, str(ROOT/'simulator'))
sys.path.insert(0, str(ROOT/'simulator'/'benchmark'))
import project2_sim
from controllers import Settings, joint_freshness_choice as base_choice
from saturated_sim import simulate_saturated
from run_practical_benchmark import PracticalPhasedExperiment


def admission_choice(*args, **kwargs):
    kwargs['allow_migrate'] = False
    return base_choice(*args, **kwargs)

def run(app, mode, seed):
    s=Settings(freshness_weight=1.4)
    if mode=='allocation_only':
        s=replace(s, window_min=8, window_max=8)
    if app=='original_alternating':
        return simulate_saturated('freshness_joint',rollout_workers=4,settings=s,
                                  seed=seed,phase_ms=160_000,regime='alternating',
                                  warmup_ms=320_000,measure_ms=640_000)
    cfg=json.loads((ROOT/'simulator'/'benchmark'/'practical_rl_phases.json').read_text())
    s=replace(s,max_staleness=cfg['max_staleness_versions'],update_every=cfg['policy_update_every_accepted'],
              total_workers=cfg['total_workers'],switch_cost_ms=cfg['switch_cost_ms'])
    e=PracticalPhasedExperiment('freshness_joint',cfg,seed=seed,rollout_workers=4,settings=s)
    return e.run_saturated(warmup_ms=240_000,measure_ms=480_000)

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
    seeds=[2026] if a.smoke else range(2026,2036)
    out = ROOT / 'evaluation' / ('isolated_ablation_runs_smoke.csv' if a.smoke else 'isolated_ablation_runs.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    rows=[]
    for app in ['original_alternating','mixed_stage']:
        for mode in ['admission_only','allocation_only']:
            project2_sim.joint_freshness_choice=admission_choice if mode=='admission_only' else base_choice
            for seed in seeds:
                d=run(app,mode,seed)
                r={'workload':app,'ablation':mode,'seed':seed}
                r.update({k:d[k] for k in ['accepted_per_s','mean_lag_accepted','accepted_lag_le1_pct',
                                           'p95_lag_accepted','p95_queue_wait_s','p95_launch_to_train_s',
                                           'wasted_rollout_pct','migration_count']})
                rows.append(r)
                with out.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                print(app,mode,seed,d['accepted_per_s'],d['mean_lag_accepted'],flush=True)
    project2_sim.joint_freshness_choice=base_choice

if __name__=='__main__': main()
