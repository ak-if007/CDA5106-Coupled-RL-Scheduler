"""Regression checks for fixed-horizon, clock-phase saturated evaluation."""
import unittest
from dataclasses import replace
from controllers import Settings
from saturated_sim import SaturatedExperiment, simulate_saturated
from workloads import original_lab3_jobs


class SaturatedTests(unittest.TestCase):
    def setUp(self):
        self.settings=replace(Settings(),control_interval_ms=20,
                              observation_interval_ms=100,sustained_windows=1,
                              switch_cost_ms=100)

    def test_clock_phases_control_service_at_launch(self):
        e=SaturatedExperiment('static',rollout_workers=1,settings=self.settings,
                              seed=101,phase_ms=1000)
        e.dispatch_rollout()
        a=e.jobs[0]
        self.assertEqual(a['phase'],0)
        base=original_lab3_jobs()[a['lab3_source_job_id']]['duration_ms']
        self.assertEqual(a['duration_ms'],max(1,round(base*0.45)))
        for w in e.workers:
            if w.status=='rollout':w.status='idle';w.assigned=None
        e.inflight=0
        e.now=1100  # wall clock changed, even without any arrivals
        e.dispatch_rollout()
        b=e.jobs[1]
        base2=original_lab3_jobs()[b['lab3_source_job_id']]['duration_ms']
        self.assertEqual(b['phase'],1)
        self.assertEqual(b['duration_ms'],max(1,round(base2*5.0)))

    def test_same_seed_deterministic(self):
        a=simulate_saturated('joint',settings=self.settings,seed=2031,phase_ms=2000)
        b=simulate_saturated('joint',settings=self.settings,seed=2031,phase_ms=2000)
        self.assertEqual(a,b)

    def test_measured_capacity_conservation(self):
        for mode in ('static','util_only','admission_only','joint'):
            with self.subTest(mode=mode):
                x=simulate_saturated(mode,rollout_workers=4,settings=self.settings,
                      phase_ms=2000,seed=2026)
                used=sum(x[k] for k in ('rollout_busy_worker_s','rollout_idle_worker_s',
                       'trainer_busy_worker_s','trainer_idle_worker_s','migration_worker_s'))
                self.assertAlmostEqual(used,x['total_capacity_worker_s'],places=2)
                self.assertEqual(x['measure_s'],8)

    def test_no_drain_after_fixed_horizon(self):
        x,e=simulate_saturated('static',rollout_workers=4,settings=self.settings,
                   phase_ms=1000,warmup_ms=2000,measure_ms=4000,
                   seed=2026,return_experiment=True)
        self.assertEqual(e.now,6000)
        self.assertEqual(x['horizon_s'],6)
        self.assertGreater(e.source_counter,0)
        self.assertGreater(e.inflight+len(e.queue)+sum(w.status=='train' for w in e.workers),0)

    def test_saturated_prompt_source_has_no_wait_before_generation(self):
        x,e=simulate_saturated('joint',settings=self.settings,phase_ms=1500,
              return_experiment=True)
        self.assertTrue(e.pull_source)
        self.assertTrue(all(j['release_ms']==j['rollout_start_ms'] for j in e.jobs.values()))

    def test_lag_accounting_measurement(self):
        x=simulate_saturated('joint',settings=self.settings,phase_ms=2000)
        self.assertGreaterEqual(x['accepted_lag_le1_pct'],0)
        self.assertLessEqual(x['accepted_lag_le1_pct'],100)
        self.assertLessEqual(x['p95_lag_accepted'],self.settings.max_staleness)
        self.assertTrue(x['p95_launch_to_train_s']>=x['p95_queue_wait_s'])
        for key in ('aimd_queue_decreases','aimd_rejection_decreases','aimd_both_decreases'):
            self.assertGreaterEqual(x[key],0)

    def test_steady_fast_phase_source(self):
        e=SaturatedExperiment('static',rollout_workers=4,settings=self.settings,
                              regime='trainer_constrained',phase_ms=1000)
        self.assertEqual(e.launch_phase(0),0)
        self.assertEqual(e.launch_phase(23000),0)
        e2=SaturatedExperiment('static',rollout_workers=4,settings=self.settings,
                              regime='rollout_constrained',phase_ms=1000)
        self.assertEqual(e2.launch_phase(0),1)
        self.assertEqual(e2.launch_phase(23000),1)

if __name__=='__main__':unittest.main()
