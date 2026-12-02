import unittest
from dataclasses import replace
from controllers import Settings, aimd_step, eligible_donor, queue_target
from workloads import generate, original_lab3_jobs, phase_shifted_lab3
from project2_sim import Experiment, simulate


class ControllerTests(unittest.TestCase):
    def test_aimd_congestion(self):
        s = Settings()
        self.assertEqual(aimd_step(10,20,0,0,0.0,4,s),5)
        self.assertEqual(aimd_step(10,0,2,10,0.0,4,s),5)

    def test_aimd_underutilization_and_hold(self):
        s = Settings()
        self.assertEqual(aimd_step(6,0,0,0,0.4,4,s),7)
        self.assertEqual(aimd_step(6,0,0,0,0.0,4,s),6)

    def test_queue_target(self):
        self.assertEqual(queue_target(2,Settings()),5)
        self.assertEqual(queue_target(4,Settings()),9)

    def test_symmetric_donors(self):
        s = Settings()
        self.assertTrue(eligible_donor('rollout',3,4,s))
        self.assertTrue(eligible_donor('trainer',3,4,s))
        self.assertFalse(eligible_donor('trainer',1,2,s))


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.s = replace(Settings(), switch_cost_ms=150, observation_interval_ms=100,
                         control_interval_ms=20, sustained_windows=1, max_staleness=4)

    def test_all_modes_conserve_work_and_capacity(self):
        jobs = generate('alternating',42,phase_ms=1200,phases=2,release_rate_s=75)
        for mode in ('static','util_only','admission_only','joint'):
            with self.subTest(mode=mode):
                out = simulate(jobs,mode,rollout_workers=4,settings=self.s,
                               fixed_cap=6 if mode=='static' else None)
                self.assertEqual(out['accepted']+out['rejected'],len(jobs))
                total = sum(out[k] for k in (
                    'accepted_rollout_worker_s','rejected_rollout_worker_s',
                    'rollout_idle_worker_s','trainer_busy_worker_s',
                    'trainer_idle_worker_s','migration_worker_s'))
                self.assertAlmostEqual(total,out['total_capacity_worker_s'],places=2)
                self.assertLessEqual(out['p95_lag_accepted'],self.s.max_staleness)

    def test_deterministic(self):
        jobs = generate('alternating',44,phase_ms=1400,phases=3,release_rate_s=75)
        a = simulate(jobs,'joint',rollout_workers=4,settings=self.s)
        b = simulate(jobs,'joint',rollout_workers=4,settings=self.s)
        self.assertEqual(a,b)

    def test_backpressure_delays_generation_without_dropping_jobs(self):
        jobs = generate('trainer_constrained',45,phase_ms=2000,phases=2,release_rate_s=90)
        out = simulate(jobs,'static',rollout_workers=6,settings=self.s,fixed_cap=1)
        self.assertEqual(out['accepted'] + out['rejected'],len(jobs))
        self.assertLessEqual(out['max_outstanding'],1)
        self.assertGreater(out['p95_pre_generation_wait_s'],0)

    def test_reallocation_in_either_direction(self):
        fast = generate('trainer_constrained',5,phase_ms=7000,phases=1,release_rate_s=90)
        slow = generate('rollout_constrained',6,phase_ms=7000,phases=1,release_rate_s=90)
        ea = Experiment(fast,'joint',rollout_workers=6,settings=self.s)
        ea.run()
        eb = Experiment(slow,'util_only',rollout_workers=2,settings=self.s)
        eb.run()
        self.assertIn(('rollout','trainer'),[(a,b) for _,a,b,_ in ea.moves])
        self.assertIn(('trainer','rollout'),[(a,b) for _,a,b,_ in eb.moves])

    def test_diagnostic_lag_partition_and_timeline(self):
        jobs=phase_shifted_lab3(102,phase_ms=500,phases=4,release_rate_s=30)
        experiment=Experiment(jobs,'joint',rollout_workers=4,
                              settings=self.s,collect_timeline=True,
                              sample_interval_ms=50)
        result=experiment.run()
        self.assertEqual(result['accepted_lag_gt1_count'],
                         result['lag_gt1_generation_count']+
                         result['lag_gt1_waiting_count']+
                         result['lag_gt1_both_count'])
        self.assertGreater(len(experiment.timeline),0)
        self.assertAlmostEqual(experiment.timeline[-1]['time_s'],
                               result['makespan_s'],places=3)
        self.assertGreaterEqual(result['accepted_lag_le1_pct'],0)
        self.assertLessEqual(result['accepted_lag_le1_pct'],100)
        self.assertEqual(result['migration_count'],len(experiment.migration_completions))

    def test_lag_metric_consistency(self):
        jobs=phase_shifted_lab3(107,phase_ms=2000,phases=3,release_rate_s=55)
        exp=Experiment(jobs,'joint',rollout_workers=4,settings=self.s)
        result=exp.run()
        for lag,generation,waiting in zip(exp.all_dequeued_lags,
                                           exp.generation_lags, exp.waiting_lags):
            self.assertEqual(lag,generation+waiting)
        self.assertLessEqual(result['p95_lag_accepted'],self.s.max_staleness)

    def test_lag_filter_is_not_vacuous(self):
        jobs=generate('trainer_constrained',23,phase_ms=5000,phases=2,release_rate_s=90)
        out=simulate(jobs,'util_only',rollout_workers=6,settings=self.s)
        self.assertLessEqual(out['p95_lag_accepted'],self.s.max_staleness)
        self.assertGreaterEqual(out['p95_lag_all'],out['p95_lag_accepted'])



class OriginalLab3ReuseTests(unittest.TestCase):
    def test_original_jobs_exactly_match_starter(self):
        import json
        from pathlib import Path
        raw = json.loads((Path(__file__).resolve().parent / 'lab3_original' / 'rollout_jobs.json').read_text())
        test = original_lab3_jobs()
        self.assertEqual(len(raw),72)
        self.assertEqual([{k:j[k] for k in ('id','duration_ms','tokens')} for j in test],raw)
        self.assertTrue(all(j['release_ms']==0 for j in test))

    def test_original_e3_reproduces_lab3_reference_throughput(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parent / 'lab3_original'))
        from posttrain_sim import run_async
        original = original_lab3_jobs()
        raw = [{k:j[k] for k in ('id','duration_ms','tokens')} for j in original]
        for staleness in (0,1,2,4):
            for r in (2,4,6):
                with self.subTest(staleness=staleness,r=r):
                    old = run_async(raw,r,8-r,95,4,staleness)
                    new = simulate(original,'static',rollout_workers=r,
                                   fixed_cap=None,settings=Settings(max_staleness=staleness))
                    self.assertEqual(new['accepted_per_s'],old['trajectories_s'])

    def test_optional_extension_is_repeated_lab3_jobs(self):
        original=original_lab3_jobs()
        p=phase_shifted_lab3(101,phase_ms=1000,phases=4,release_rate_s=30)
        self.assertTrue(p)
        self.assertEqual(p,phase_shifted_lab3(101,phase_ms=1000,phases=4,release_rate_s=30))
        for job in p:
            source=original[job['lab3_source_job_id']]
            self.assertEqual(job['tokens'],source['tokens'])
            scale = 0.45 if job['phase'] % 2==0 else 5.0
            self.assertEqual(job['duration_ms'],max(1,round(source['duration_ms']*scale)))

if __name__ == '__main__':
    unittest.main(verbosity=2)
