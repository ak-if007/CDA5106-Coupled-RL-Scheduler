"""Fixed-horizon, always-available prompt-source experiment.

A prompt is pulled only when a rollout worker is admitted. Its service duration
is determined by the *wall-clock phase at that launch*, not by the time at
which the prompt was first made available. This is distinct from the finite
arrival/phase-at-release experiment preserved in run_robustness.py.

No post-arrival backlog is drained; observations are the difference between
cumulative counters at a warm-up marker and a fixed measurement-end marker.
"""
from __future__ import annotations
from statistics import mean
import random
from project2_sim import Experiment, pct
from workloads import original_lab3_jobs


class SaturatedExperiment(Experiment):
    def __init__(self, mode, *, rollout_workers=4, settings=None, fixed_cap=None,
                 seed=2026, phase_ms=20_000, fast_scale=0.45, slow_scale=5.0,
                 regime='alternating', collect_timeline=False, sample_interval_ms=1000):
        from controllers import Settings
        if settings is None:
            settings=Settings()
        if regime not in ('alternating', 'trainer_constrained', 'rollout_constrained'):
            raise ValueError('bad saturated regime')
        if phase_ms <= 0 or fast_scale <= 0 or slow_scale <= 0:
            raise ValueError('positive phase length/scales required')
        self.base_jobs=original_lab3_jobs()
        self.source_offset=random.Random(seed).randrange(len(self.base_jobs))
        self.source_counter=0
        self.source_seed=seed
        self.phase_ms=phase_ms
        self.fast_scale=fast_scale
        self.slow_scale=slow_scale
        self.regime=regime
        super().__init__([],mode,rollout_workers=rollout_workers,settings=settings,
                         fixed_cap=fixed_cap,collect_timeline=collect_timeline,
                         sample_interval_ms=sample_interval_ms)
        self.pull_source=True
        self.source_phase_starts=[]
        self.started_by_phase={}

    def launch_phase(self, now_ms):
        if self.regime=='trainer_constrained':
            return 0
        if self.regime=='rollout_constrained':
            return 1
        return int(now_ms//self.phase_ms) % 2

    def dispatch_rollout(self):
        for w in self.workers:
            if w.role!='rollout' or w.status!='idle':
                continue
            if self.window is not None and self.inflight+len(self.queue)>=self.window:
                break
            base=self.base_jobs[(self.source_offset+self.source_counter)%len(self.base_jobs)]
            phase=self.launch_phase(self.now)
            scale=self.fast_scale if phase==0 else self.slow_scale
            duration=max(1,int(round(base['duration_ms']*scale)))
            jid=self.source_counter
            self.source_counter+=1
            job=dict(id=jid, duration_ms=duration, tokens=base['tokens'],
                     phase=phase, release_ms=self.now, policy_version=self.version,
                     rollout_start_ms=self.now, lab3_source_job_id=base['id'])
            self.jobs[jid]=job
            self.released+=1
            self.started_by_phase[phase]=self.started_by_phase.get(phase,0)+1
            w.status='rollout'
            w.assigned=jid
            self.inflight+=1
            self.run_durations.append(duration)
            self.push(self.now+duration,'rollout_done',w.wid)
        self.max_outstanding=max(self.max_outstanding,self.inflight+len(self.queue))

    def _snapshot(self):
        numeric=['busy_roll_ms','busy_train_ms','idle_roll_ms','idle_train_ms','migration_ms',
                 'accepted_generated_ms','rejected_generated_ms','trained','rejected',
                 'completed_rollouts','migrations','source_counter']
        listmetrics=['accepted_lags','accepted_generation_lags','accepted_waiting_lags',
                     'all_dequeued_lags','queue_waits','release_to_admission',
                     'pre_generation_waits','generation_lags','waiting_lags',
                     'moves','migration_completions','window_changes']
        snap={k:getattr(self,k) for k in numeric}
        snap.update({k:len(getattr(self,k)) for k in listmetrics})
        snap['triggers']=dict(self.aimd_decrease_triggers)
        snap['trigger_gen']=self.aimd_rejection_generation_dominated
        snap['trigger_wait']=self.aimd_rejection_waiting_dominated
        snap['now']=self.now
        snap['rollout_allocated']=sum(w.role=='rollout' and w.status!='switch' for w in self.workers)
        snap['trainer_allocated']=sum(w.role=='trainer' and w.status!='switch' for w in self.workers)
        return snap

    def run_saturated(self, *, warmup_ms=20_000, measure_ms=80_000):
        if warmup_ms <= 0 or measure_ms <= 0:
            raise ValueError('positive warmup and measure durations required')
        self.measure_start_ms=float(warmup_ms)
        self.measure_end_ms=float(warmup_ms+measure_ms)
        self.push(self.measure_start_ms,'start_measure',None)
        self.push(self.measure_end_ms,'end_measure',None)
        self.dispatch_rollout()  # prompt source is always available
        start=None
        end=None
        for _ in range(8_000_000):
            if not self.events:
                raise RuntimeError('No runnable events before measurement horizon')
            from heapq import heappop
            at, _, kind, payload=heappop(self.events)
            self.advance(at)
            if kind=='start_measure':
                start=self._snapshot()
            elif kind=='end_measure':
                end=self._snapshot()
                break  # Never drain work after measurement period.
            elif kind=='rollout_done':
                w=self.workers[payload]
                assert w.status=='rollout'
                j=self.jobs[w.assigned]
                j['finished_rollout_ms']=self.now
                self.recent_rollout_ms.append(j['duration_ms'])
                j['generation_lag']=self.version-j['policy_version']
                self.queue.append(w.assigned)
                self.inflight-=1
                self.completed_rollouts+=1
                w.status='idle'
                w.assigned=None
            elif kind=='train_done':
                w=self.workers[payload]
                completed_training=self.jobs[w.assigned]
                self.recent_train_ms.append(completed_training.get('train_ms',self.s.train_ms))
                assert w.status=='train'
                w.status='idle'
                w.assigned=None
                self.trained+=1
                self.accepted_since_version+=1
                if self.accepted_since_version>=self.s.update_every:
                    self.version+=1
                    self.accepted_since_version=0
            elif kind=='fast_tick':
                self.fast_tick()
            elif kind=='slow_tick':
                if self.migration_enabled:
                    self.slow_tick()
            elif kind=='sample_tick':
                self.record_timeline()
                self.push(self.now+self.sample_interval_ms,'sample_tick',None)
            elif kind=='switch_done':
                w=self.workers[payload]
                assert w.status=='switch'
                self.migration_completions.append((self.now,w.role,w.switch_to,w.wid))
                w.role=w.switch_to
                w.switch_to=None
                w.status='idle'
                self.migration_in_progress=False
            else:
                raise ValueError(f'Unexpected event kind: {kind}')
            self.dispatch_train()
            self.dispatch_rollout()
        else:
            raise RuntimeError('Maximum events exceeded')
        if start is None or end is None:
            raise RuntimeError('Missing measurement marker')
        delta=lambda k: end[k]-start[k]
        dur_s=measure_ms/1000
        worker_capacity_ms=self.s.total_workers*measure_ms
        busy_roll=delta('busy_roll_ms')
        busy_train=delta('busy_train_ms')
        idle_roll=delta('idle_roll_ms')
        idle_train=delta('idle_train_ms')
        switch=delta('migration_ms')
        if abs(worker_capacity_ms-(busy_roll+busy_train+idle_roll+idle_train+switch))>1e-5*worker_capacity_ms:
            raise AssertionError('Capacity conservation in measured window failed')
        pick=lambda k:getattr(self,k)[start[k]:end[k]]
        lags=pick('accepted_lags')
        glags=pick('accepted_generation_lags')
        wlags=pick('accepted_waiting_lags')
        reason_counts={r:sum((g>=2 if r=='generation' else (g<2 and w>=2 if r=='waiting' else g==1 and w==1))
                             for g,w in zip(glags,wlags) if g+w>1)
                       for r in ('generation','waiting','both')}
        rejected_ms=delta('rejected_generated_ms')
        accepted_ms=delta('accepted_generated_ms')
        result={
            'regime':self.regime,
            'mode':self.mode,
            'source_mode':'saturated_clock_launch',
            'seed':self.source_seed,
            'phase_s':self.phase_ms/1000,
            'warmup_s':warmup_ms/1000,
            'measure_s':dur_s,
            'horizon_s':(warmup_ms+measure_ms)/1000,
            'rollout_workers_initial':self.initial_rollout_workers,
            'fixed_cap':self.original_fixed_cap if self.original_fixed_cap is not None else '',
            'offered_prompts':'always_available',
            'started':delta('source_counter'),
            'completed_rollouts':delta('completed_rollouts'),
            'accepted':delta('trained'),
            'rejected':delta('rejected'),
            'accepted_per_s':round(delta('trained')/dur_s,5),
            'p95_queue_wait_s':round(pct(pick('queue_waits'),95)/1000,5),
            'p95_launch_to_train_s':round(pct(pick('release_to_admission'),95)/1000,5),
            'mean_lag_accepted':round(mean(lags),5) if lags else 0.0,
            'p95_lag_accepted':pct(lags,95),
            'p95_lag_all':pct(pick('all_dequeued_lags'),95),
            'accepted_lag_le1_pct':round(100*sum(v<=1 for v in lags)/len(lags),4) if lags else 0,
            **{'accepted_lag_'+str(i)+'_pct':round(100*sum(v==i for v in lags)/len(lags),4) if lags else 0
               for i in range(self.s.max_staleness+1)},
            'mean_generation_lag_accepted':round(mean(glags),5) if glags else 0,
            'mean_waiting_lag_accepted':round(mean(wlags),5) if wlags else 0,
            'lag_gt1_generation_count':reason_counts['generation'],
            'lag_gt1_waiting_count':reason_counts['waiting'],
            'lag_gt1_both_count':reason_counts['both'],
            'wasted_rollout_pct':round(100*rejected_ms/(rejected_ms+accepted_ms),4) if rejected_ms+accepted_ms else 0,
            'rejected_rollout_worker_s':round(rejected_ms/1000,4),
            'accepted_rollout_worker_s':round(accepted_ms/1000,4),
            'rollout_busy_worker_s':round(busy_roll/1000,4),
            'rollout_idle_worker_s':round(idle_roll/1000,4),
            'trainer_busy_worker_s':round(busy_train/1000,4),
            'trainer_idle_worker_s':round(idle_train/1000,4),
            'migration_worker_s':round(switch/1000,4),
            'total_capacity_worker_s':round(worker_capacity_ms/1000,4),
            'rollout_util_pct':round(100*busy_roll/(busy_roll+idle_roll),4) if busy_roll+idle_roll else 0,
            'trainer_util_pct':round(100*busy_train/(busy_train+idle_train),4) if busy_train+idle_train else 0,
            'migration_count':delta('migrations'),
            'migrations_before_measure':start['migrations'],
            'direct_decisions_total':len(self.direct_decisions),
            'migration_count_total':end['migrations'],
            'rollout_workers_at_measure_start':start['rollout_allocated'],
            'trainer_workers_at_measure_start':start['trainer_allocated'],
            'rollout_workers_at_measure_end':end['rollout_allocated'],
            'trainer_workers_at_measure_end':end['trainer_allocated'],
            'average_rollout_workers_in_measure':round((busy_roll+idle_roll)/measure_ms,5),
            'average_trainer_workers_in_measure':round((busy_train+idle_train)/measure_ms,5),
            'queue_target_versions_setting':self.s.queue_target_versions if self.s.queue_target_versions is not None else '',
            'utilization_low_setting':self.s.utilization_low,
            'aimd_queue_decreases':end['triggers']['queue_only']-start['triggers']['queue_only'],
            'aimd_rejection_decreases':end['triggers']['rejection_only']-start['triggers']['rejection_only'],
            'aimd_both_decreases':end['triggers']['both']-start['triggers']['both'],
            'trigger_rejected_generation':end['trigger_gen']-start['trigger_gen'],
            'trigger_rejected_waiting':end['trigger_wait']-start['trigger_wait'],
            'max_staleness':self.s.max_staleness,
        }
        self.summary=result
        return result


def simulate_saturated(mode, *, rollout_workers=4, settings=None, fixed_cap=None,
                       seed=2026, phase_ms=20_000, regime='alternating',
                       warmup_ms=None, measure_ms=None,
                       fast_scale=0.45, slow_scale=5.0,
                       collect_timeline=False, return_experiment=False):
    exp=SaturatedExperiment(mode,rollout_workers=rollout_workers,settings=settings,
                            fixed_cap=fixed_cap,seed=seed,phase_ms=phase_ms,
                            regime=regime,fast_scale=fast_scale,slow_scale=slow_scale,
                            collect_timeline=collect_timeline)
    if warmup_ms is None:
        warmup_ms=2*phase_ms
    if measure_ms is None:
        measure_ms=4*phase_ms
    result=exp.run_saturated(warmup_ms=warmup_ms,measure_ms=measure_ms)
    return (result,exp) if return_experiment else result
