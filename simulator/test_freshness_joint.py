"""Unit and integration tests for the exploratory freshness-aware joint planner."""
import unittest
from dataclasses import replace
from controllers import Settings, predict_joint_candidate, joint_freshness_choice
from saturated_sim import simulate_saturated
from project2_sim import simulate
from workloads import original_lab3_jobs

class TestFreshnessJoint(unittest.TestCase):
    def setUp(self):
        self.s=replace(Settings(),observation_interval_ms=250,
                       control_interval_ms=100,switch_cost_ms=250,
                       joint_cooldown_ms=500)

    def test_candidate_capacity_and_limits(self):
        m=predict_joint_candidate(4,4,[80,90,100,110],self.s)
        self.assertLessEqual(m['accepted_rate'],m['raw_rate'])
        self.assertTrue(0<=m['fresh_le1_frac']<=1)
        self.assertTrue(0<=m['stale_frac']<=1)
        self.assertGreater(m['expected_version_interval_ms'],0)
        with self.assertRaises(ValueError):
            predict_joint_candidate(0,4,[100],self.s)
        with self.assertRaises(ValueError):
            predict_joint_candidate(4,0,[100],self.s)

    def test_duration_dependent_freshness(self):
        short=predict_joint_candidate(3,3,[200]*10,self.s)
        long=predict_joint_candidate(3,3,[50]*5+[350]*5,self.s)
        self.assertGreater(short['fresh_le1_frac'],long['fresh_le1_frac'])

    def test_joint_action_is_valid_and_deterministic(self):
        past=[65,70,76,92,100]*5
        a=joint_freshness_choice(4,8,past,2,self.s)
        b=joint_freshness_choice(4,8,list(past),2,self.s)
        self.assertEqual(a,b)
        self.assertTrue(1<=a['rollout_workers']<self.s.total_workers)
        self.assertLessEqual(abs(a['rollout_workers']-4),1)
        self.assertTrue(self.s.window_min<=a['window']<=self.s.window_max)
        self.assertEqual(len(past),25)

    def test_cooldown_disallows_reallocation(self):
        a=joint_freshness_choice(4,8,[60]*20,0,self.s,allow_migrate=False)
        self.assertEqual(a['rollout_workers'],4)

    def test_invalid_settings(self):
        with self.assertRaises(AssertionError):replace(self.s,freshness_weight=-1).validate()

    def test_saturated_determinism_and_capacity(self):
        a=simulate_saturated('freshness_joint',seed=3030,phase_ms=1500,
            warmup_ms=3000,measure_ms=6000,settings=self.s)
        b=simulate_saturated('freshness_joint',seed=3030,phase_ms=1500,
            warmup_ms=3000,measure_ms=6000,settings=self.s)
        self.assertEqual(a,b)
        used=sum(a[k] for k in ('rollout_busy_worker_s','rollout_idle_worker_s',
                'trainer_busy_worker_s','trainer_idle_worker_s','migration_worker_s'))
        self.assertAlmostEqual(used,a['total_capacity_worker_s'],places=2)
        self.assertGreaterEqual(a['accepted_per_s'],0)
        self.assertLessEqual(a['p95_lag_accepted'],self.s.max_staleness)

    def test_lab3_job_conservation(self):
        jobs=original_lab3_jobs()
        result=simulate(jobs,'freshness_joint',rollout_workers=4,settings=self.s)
        self.assertEqual(result['accepted']+result['rejected'],len(jobs))
        self.assertEqual(result['jobs'],len(jobs))

    def test_no_extra_fast_aimd_tick(self):
        result,exp=simulate_saturated('freshness_joint',settings=self.s,
                 seed=3030,phase_ms=1500,warmup_ms=3000,measure_ms=3000,
                 return_experiment=True)
        self.assertEqual(sum(exp.aimd_decrease_triggers.values()),0)
        self.assertGreater(len(exp.freshness_decisions),0)

if __name__=='__main__':unittest.main()
