"""Regression tests for phase-aware training demand (no GPU execution)."""
import json,unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from collections import deque
from controllers import Settings
from benchmark.run_practical_benchmark import PracticalPhasedExperiment, run_one

CFG=json.loads((Path(__file__).parent/'practical_rl_phases.json').read_text())

class PracticalBenchmarkTests(unittest.TestCase):
    def test_phase_at_rollout_launch_sets_both_services(self):
        for phase in (0,1):
            e=PracticalPhasedExperiment('static', CFG, seed=101,rollout_workers=4,settings=Settings())
            e.now=phase*CFG['phase_duration_s']*1000
            e.dispatch_rollout()
            x=e.jobs[e.workers[0].assigned]
            self.assertEqual(x['train_ms'],CFG['phases'][phase]['trainer_service_ms'])
            self.assertEqual(x['phase'],phase)

    def test_planner_uses_only_completed_training_history(self):
        e=PracticalPhasedExperiment('freshness_joint',CFG,seed=101,rollout_workers=4,settings=Settings())
        e.recent_rollout_ms.append(100.0)
        e.recent_train_ms.extend([250.0,300.0])
        with patch('project2_sim.joint_freshness_choice',return_value=None) as planner:
            e.freshness_joint_tick()
        self.assertEqual(planner.call_args.args[4].train_ms,275)
        self.assertEqual(e.s.train_ms,95)

    def test_window_and_worker_capacity_conserved(self):
        c=dict(CFG); c['warmup_cycles']=0.05;c['measurement_cycles']=0.05
        a,e=run_one(c,'freshness_joint',seed=101,r=4,weight=1.4)
        self.assertAlmostEqual(a['total_capacity_worker_s'],
             a['rollout_busy_worker_s']+a['rollout_idle_worker_s']+
             a['trainer_busy_worker_s']+a['trainer_idle_worker_s']+
             a['migration_worker_s'],places=2)
        self.assertGreaterEqual(a['accepted_per_s'],0)

if __name__=='__main__':unittest.main()
