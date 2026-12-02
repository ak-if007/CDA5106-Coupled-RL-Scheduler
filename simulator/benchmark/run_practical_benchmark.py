"""Mixed-stage workload simulator and coupled/static evaluation helper.

Service times are synthetic. The planner observes completed durations only.
"""
from dataclasses import replace
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers import Settings
from saturated_sim import SaturatedExperiment

class PracticalPhasedExperiment(SaturatedExperiment):
    def __init__(self, mode, config, *, seed, rollout_workers, fixed_cap=None,
                 settings=Settings(), collect_timeline=False):
        self.config=config
        self.phases=config['phases']
        assert len(self.phases)==2
        super().__init__(mode,seed=seed,rollout_workers=rollout_workers,
                         fixed_cap=fixed_cap,settings=settings,
                         phase_ms=int(config['phase_duration_s']*1000),
                         regime='alternating',collect_timeline=collect_timeline)
    def dispatch_rollout(self):
        for w in self.workers:
            if w.role!='rollout' or w.status!='idle':
                continue
            if self.window is not None and self.inflight+len(self.queue)>=self.window:
                break
            base=self.base_jobs[(self.source_offset+self.source_counter)%len(self.base_jobs)]
            phase=self.launch_phase(self.now)
            spec=self.phases[phase]
            duration=max(1,int(round(base['duration_ms']*spec['rollout_duration_multiplier'])))
            jid=self.source_counter
            self.source_counter+=1
            job=dict(id=jid,duration_ms=duration,tokens=base['tokens'],
                     train_ms=spec['trainer_service_ms'],phase=phase,
                     release_ms=self.now,policy_version=self.version,
                     rollout_start_ms=self.now,lab3_source_job_id=base['id'])
            self.jobs[jid]=job
            self.released+=1
            self.started_by_phase[phase]=self.started_by_phase.get(phase,0)+1
            w.status='rollout';w.assigned=jid;self.inflight+=1
            self.run_durations.append(duration)
            self.push(self.now+duration,'rollout_done',w.wid)
        self.max_outstanding=max(self.max_outstanding,self.inflight+len(self.queue))
    def freshness_joint_tick(self):
        # Current phase train service time must NOT be read directly by the
        # controller. It receives the mean of *completed* trainer jobs only.
        if self.recent_train_ms:
            historic_train_ms=max(1,round(mean(self.recent_train_ms)))
            prev=self.s
            self.s=replace(prev,train_ms=historic_train_ms)
            try:
                return super().freshness_joint_tick()
            finally:
                self.s=prev
        return super().freshness_joint_tick()
    def coordinated_tick(self):
        if self.recent_train_ms:
            prev=self.s
            self.s=replace(prev,train_ms=max(1,round(mean(self.recent_train_ms))))
            try:
                return super().coordinated_tick()
            finally:
                self.s=prev
        return super().coordinated_tick()


def run_one(cfg,mode,seed,r=4,cap=None,weight=None,timeline=False):
    s=Settings(max_staleness=cfg['max_staleness_versions'],
               update_every=cfg['policy_update_every_accepted'],
               total_workers=cfg['total_workers'],
               switch_cost_ms=cfg['switch_cost_ms'])
    if weight is not None:s=replace(s,freshness_weight=weight)
    e=PracticalPhasedExperiment(mode,cfg,seed=seed,rollout_workers=r,
                                  fixed_cap=cap,settings=s,collect_timeline=timeline)
    a=e.run_saturated(warmup_ms=cfg['warmup_cycles']*2*cfg['phase_duration_s']*1000,
                        measure_ms=cfg['measurement_cycles']*2*cfg['phase_duration_s']*1000)
    a.update(policy=mode,phase_mix=cfg['benchmark_id'],train_ms_mode='per_job_from_phase',
             prediction_train_ms_mode='past_32_completed_trainer_services')
    return a,e


