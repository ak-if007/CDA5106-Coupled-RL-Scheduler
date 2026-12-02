"""Discrete-event asynchronous post-training study extending Lab 3.

Unlike Lab 3, workers are role-switchable, jobs have external release times,
rollout starts can be delayed, and policy lag is observable before filtering.
This is a CPU *simulation*, not actual LLM weights or GPU migration.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from heapq import heappush, heappop
from math import ceil
from statistics import mean

from controllers import Settings, aimd_step, eligible_donor, coordinated_choice, joint_freshness_choice, queue_target as queue_target_for_diagnostics


def pct(vals, p: float) -> float:
    if not vals:
        return 0.0
    a = sorted(vals)
    return float(a[max(0, ceil(p / 100 * len(a)) - 1)])


@dataclass
class Worker:
    wid: int
    role: str  # rollout | trainer
    status: str = 'idle'  # idle | rollout | train | switch
    switch_to: str | None = None
    last_ms: float = 0.0
    busy_since: float = 0.0
    observed_busy: float = 0.0
    observed_alloc: float = 0.0
    busy_by_role: float = 0.0  # only used for diagnostics
    prev_busy: float = 0.0
    prev_alloc: float = 0.0
    assigned: int | None = None


class Experiment:
    def __init__(self, jobs: list[dict], mode: str, *, rollout_workers: int,
                 settings: Settings = Settings(), fixed_cap: int | None = None,
                 backpressure_only: bool = False, migration_enabled: bool = True,
                 collect_timeline: bool = False, sample_interval_ms: int = 1000):
        settings.validate()
        valid = {'static', 'util_only', 'joint', 'admission_only', 'coordinated', 'freshness_joint'}
        if mode not in valid:
            raise ValueError(f'mode must be one of {valid}')
        if not 1 <= rollout_workers < settings.total_workers:
            raise ValueError('rollout_workers must be between 1 and total_workers-1')
        if mode == 'static' and fixed_cap is not None and not settings.window_min <= fixed_cap <= settings.window_max:
            raise ValueError('bad fixed cap')
        ids = [j['id'] for j in jobs]
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate job ids')
        if any(j['duration_ms'] <= 0 or j['release_ms'] < 0 for j in jobs):
            raise ValueError('invalid job duration/release')
        self.jobs = {j['id']: dict(j) for j in jobs}
        self.total_jobs = len(jobs)
        self.mode = mode
        self.s = settings
        self.window = fixed_cap if mode == 'static' else (
            min(settings.window_max, max(settings.window_min, rollout_workers + 4)) if mode in ('joint','admission_only','coordinated','freshness_joint') else None
        )
        self.original_fixed_cap = fixed_cap
        self.initial_rollout_workers = rollout_workers
        self.workers = [Worker(i, 'rollout' if i < rollout_workers else 'trainer')
                        for i in range(settings.total_workers)]
        self.pending = deque()
        self.queue = deque()
        self.events = []
        self.serial = 0
        self.now = 0.0
        self.inflight = 0
        self.released = 0
        self.completed_rollouts = 0
        self.trained = 0
        self.rejected = 0
        self.rejected_generated_ms = 0.0
        self.accepted_generated_ms = 0.0
        self.version = 0
        self.accepted_since_version = 0
        self.run_durations = []
        self.release_to_admission = []
        self.pre_generation_waits = []
        self.queue_waits = []
        self.all_dequeued_lags = []
        self.accepted_lags = []
        self.generation_lags = []
        self.waiting_lags = []
        self.accepted_generation_lags = []
        self.accepted_waiting_lags = []
        self.accepted_lag2_causes = {'generation':0,'waiting':0,'both':0}
        self.rejection_window = 0
        self.rejection_window_generation = 0
        self.rejection_window_waiting = 0
        self.aimd_decrease_triggers = {'queue_only':0, 'rejection_only':0, 'both':0}
        self.aimd_rejection_generation_dominated = 0
        self.aimd_rejection_waiting_dominated = 0
        self.dequeued_window = 0
        self.idle_train_window = 0.0
        self.train_capacity_window = 0.0
        self.last_tick_idle_train = 0.0
        self.last_tick_train_capacity = 0.0
        self.role_streak = {'rollout': 0, 'trainer': 0}
        self.migration_in_progress = False
        self.migrations = 0
        self.moves = []
        self.migration_completions = []
        self.window_changes = []
        self.recent_rollout_ms = deque(maxlen=32)
        self.recent_train_ms = deque(maxlen=32)
        self.direct_decisions = []
        self.freshness_decisions = []
        self.last_joint_move_ms = -1.e12
        self.collect_timeline = collect_timeline
        self.timeline = []
        self.sample_interval_ms = sample_interval_ms
        if collect_timeline and sample_interval_ms <= 0:
            raise ValueError('sample_interval_ms must be positive')
        self.migration_ms = 0.0
        self.busy_roll_ms = 0.0
        self.busy_train_ms = 0.0
        self.idle_roll_ms = 0.0
        self.idle_train_ms = 0.0
        self.sum_queue = 0.0
        self.last_clock = 0.0
        self.max_queue = 0
        self.max_outstanding = 0
        self.min_window = self.window
        self.max_window = self.window
        # Group same-timestamp releases for efficiency.
        releases = {}
        for j in sorted(jobs, key=lambda x: (x['release_ms'], x['id'])):
            releases.setdefault(float(j['release_ms']), []).append(j['id'])
        for when, ids_ in releases.items():
            self.push(when, 'release', ids_)
        if self.mode in ('joint','admission_only','coordinated'):
            self.push(settings.control_interval_ms, 'fast_tick', None)
        if self.mode in ('joint','util_only','coordinated','freshness_joint') and migration_enabled:
            self.push(settings.observation_interval_ms, 'slow_tick', None)
        self.migration_enabled = migration_enabled
        if self.collect_timeline:
            self.push(0, 'sample_tick', None)

    def push(self, when, kind, payload):
        self.serial += 1
        heappush(self.events, (when, self.serial, kind, payload))

    def advance(self, when):
        elapsed = when - self.last_clock
        if elapsed < -1e-7:
            raise RuntimeError('Event clock went backwards')
        self.sum_queue += len(self.queue) * elapsed
        for w in self.workers:
            if w.status == 'switch':
                self.migration_ms += elapsed
            elif w.role == 'rollout':
                w.observed_alloc += elapsed
                if w.status == 'rollout':
                    self.busy_roll_ms += elapsed
                    w.observed_busy += elapsed
                else:
                    self.idle_roll_ms += elapsed
            else:
                self.train_capacity_window += elapsed
                if w.status == 'train':
                    self.busy_train_ms += elapsed
                    w.observed_busy += elapsed
                else:
                    self.idle_train_ms += elapsed
                    self.idle_train_window += elapsed
                w.observed_alloc += elapsed
        self.now = when
        self.last_clock = when

    def role_workers(self, role):
        return [w for w in self.workers if w.role == role and w.status != 'switch']

    def dispatch_train(self):
        for w in self.workers:
            if w.role != 'trainer' or w.status != 'idle':
                continue
            while self.queue and w.status == 'idle':
                j_id = self.queue.popleft()
                j = self.jobs[j_id]
                lag = self.version - j['policy_version']
                self.all_dequeued_lags.append(lag)
                self.generation_lags.append(j['generation_lag'])
                self.waiting_lags.append(lag - j['generation_lag'])
                self.dequeued_window += 1
                self.queue_waits.append(self.now - j['finished_rollout_ms'])
                self.release_to_admission.append(self.now - j['release_ms'])
                if lag > self.s.max_staleness:
                    self.rejected += 1
                    self.rejection_window += 1
                    if j['generation_lag'] > self.s.max_staleness:
                        self.rejection_window_generation += 1
                    else:
                        self.rejection_window_waiting += 1
                    self.rejected_generated_ms += j['duration_ms']
                    continue
                self.accepted_lags.append(lag)
                self.accepted_generation_lags.append(j['generation_lag'])
                self.accepted_waiting_lags.append(lag - j['generation_lag'])
                if lag > 1:
                    gen = j['generation_lag']
                    wait = lag - gen
                    if gen >= 2:
                        self.accepted_lag2_causes['generation'] += 1
                    elif wait >= 2:
                        self.accepted_lag2_causes['waiting'] += 1
                    else:
                        self.accepted_lag2_causes['both'] += 1
                self.accepted_generated_ms += j['duration_ms']
                w.status = 'train'
                w.assigned = j_id
                self.push(self.now + j.get('train_ms', self.s.train_ms), 'train_done', w.wid)
        self.max_queue = max(self.max_queue, len(self.queue))

    def dispatch_rollout(self):
        for w in self.workers:
            if w.role != 'rollout' or w.status != 'idle' or not self.pending:
                continue
            if self.window is not None and self.inflight + len(self.queue) >= self.window:
                break
            jid = self.pending.popleft()
            j = self.jobs[jid]
            j['policy_version'] = self.version
            j['rollout_start_ms'] = self.now
            self.pre_generation_waits.append(self.now - j['release_ms'])
            self.run_durations.append(j['duration_ms'])
            w.status = 'rollout'
            w.assigned = jid
            self.inflight += 1
            self.push(self.now + j['duration_ms'], 'rollout_done', w.wid)
        self.max_outstanding = max(self.max_outstanding, self.inflight + len(self.queue))

    def fast_tick(self):
        tr_idle = self.idle_train_window - self.last_tick_idle_train
        tr_cap = self.train_capacity_window - self.last_tick_train_capacity
        idle_frac = tr_idle / tr_cap if tr_cap > 0 else 0
        self.last_tick_idle_train = self.idle_train_window
        self.last_tick_train_capacity = self.train_capacity_window
        trainer_count = len(self.role_workers('trainer'))
        new = aimd_step(self.window, len(self.queue), self.rejection_window,
                        self.dequeued_window, idle_frac, max(trainer_count, 1), self.s)
        rejection_fraction = self.rejection_window / self.dequeued_window if self.dequeued_window else 0
        queue_trigger = len(self.queue) > queue_target_for_diagnostics(trainer_count,self.s)
        reject_trigger = rejection_fraction > self.s.rejection_threshold
        if new < self.window:
            reason = ('both' if queue_trigger and reject_trigger else
                      'queue_only' if queue_trigger else 'rejection_only')
            self.aimd_decrease_triggers[reason] += 1
            if reject_trigger:
                self.aimd_rejection_generation_dominated += self.rejection_window_generation
                self.aimd_rejection_waiting_dominated += self.rejection_window_waiting
        self.rejection_window = self.dequeued_window = 0
        self.rejection_window_generation = self.rejection_window_waiting = 0
        if new != self.window:
            self.window_changes.append((self.now, self.window, new))
            self.window = new
            self.min_window = new if self.min_window is None else min(self.min_window, new)
            self.max_window = new if self.max_window is None else max(self.max_window, new)
        self.push(self.now + self.s.control_interval_ms, 'fast_tick', None)

    def slow_tick(self):
        if self.mode == 'freshness_joint':
            return self.freshness_joint_tick()
        if self.mode == 'coordinated':
            return self.coordinated_tick()
        # Observe the utilization of *each* worker in the last interval.
        underused = {}
        for role in ('rollout','trainer'):
            pool = self.role_workers(role)
            low = 0
            for w in pool:
                alloc = w.observed_alloc - w.prev_alloc
                busy = w.observed_busy - w.prev_busy
                utilization = busy / alloc if alloc > 0 else 0
                if utilization < self.s.utilization_low:
                    low += 1
            underused[role] = eligible_donor(role, low, len(pool), self.s)
        for w in self.workers:
            w.prev_busy = w.observed_busy
            w.prev_alloc = w.observed_alloc
        for role in ('rollout','trainer'):
            self.role_streak[role] = self.role_streak[role] + 1 if underused[role] else 0
        if not self.migration_in_progress:
            # Donor condition is symmetric, with corresponding demand signals.
            # Source rollout -> trainer if completed trajectories are waiting.
            # Source trainer -> rollout if jobs are waiting for rollout capacity.
            demand_train = bool(self.queue)
            demand_roll = getattr(self, 'pull_source', False) or bool(self.pending) or self.inflight > 0
            selected = None
            if (self.role_streak['rollout'] >= self.s.sustained_windows
                    and demand_train):
                selected = ('rollout', 'trainer')
            elif (self.role_streak['trainer'] >= self.s.sustained_windows
                    and demand_roll):
                selected = ('trainer', 'rollout')
            if selected:
                old, new = selected
                idle = [w for w in self.role_workers(old) if w.status == 'idle']
                if idle and len(self.role_workers(old)) > 1:
                    w = idle[0]
                    w.status = 'switch'
                    w.switch_to = new
                    self.migration_in_progress = True
                    self.migrations += 1
                    self.moves.append((self.now, old, new, w.wid))
                    self.role_streak = {'rollout': 0, 'trainer': 0}
                    self.push(self.now + self.s.switch_cost_ms, 'switch_done', w.wid)
        self.push(self.now + self.s.observation_interval_ms, 'slow_tick', None)

    def coordinated_tick(self):
        """Slower controller; reads W and queue from the *fast* AIMD loop."""
        for w in self.workers:
            w.prev_busy=w.observed_busy
            w.prev_alloc=w.observed_alloc
        if not self.migration_in_progress:
            r=len(self.role_workers('rollout'))
            t=len(self.role_workers('trainer'))
            recent_ms=(sum(self.recent_rollout_ms)/len(self.recent_rollout_ms)
                       if self.recent_rollout_ms else None)
            decision=coordinated_choice(r,t,self.window,recent_ms,len(self.queue),self.s)
            if decision:
                old,new,info=decision
                idle=[w for w in self.role_workers(old) if w.status=='idle']
                if idle:
                    w=idle[0]
                    w.status='switch'
                    w.switch_to=new
                    self.migration_in_progress=True
                    self.migrations+=1
                    self.moves.append((self.now,old,new,w.wid))
                    self.direct_decisions.append((self.now,old,new,info))
                    self.push(self.now+self.s.switch_cost_ms,'switch_done',w.wid)
        self.push(self.now+self.s.observation_interval_ms,'slow_tick',None)

    def freshness_joint_tick(self):
        """Single time-scale joint optimizer of W, worker allocation, freshness.

        Uses only *completed* rollout durations, queue length, and current
        allocation; never uses the length of any in-flight or future job.
        """
        for w in self.workers:
            w.prev_busy=w.observed_busy
            w.prev_alloc=w.observed_alloc
        if self.recent_rollout_ms and not self.migration_in_progress:
            r=len(self.role_workers('rollout'))
            t=len(self.role_workers('trainer'))
            can_move=(not self.migration_in_progress and
                      self.now-self.last_joint_move_ms>=self.s.joint_cooldown_ms)
            decision=joint_freshness_choice(r,self.window,
                       list(self.recent_rollout_ms),len(self.queue),self.s,
                       allow_migrate=can_move)
            if decision is not None:
                # A predicted migration is not available until an idle donor
                # exists. Re-plan W for the current worker split instead of
                # applying a window for an impossible future allocation.
                tentative_r=decision['rollout_workers']
                if tentative_r != r:
                    donor='rollout' if tentative_r<r else 'trainer'
                    if not any(w.status=='idle' for w in self.role_workers(donor)):
                        decision=joint_freshness_choice(r,self.window,
                            list(self.recent_rollout_ms),len(self.queue),self.s,
                            allow_migrate=False)
                target_r=decision['rollout_workers']
                target_w=decision['window']
                old_w=self.window
                if target_w != old_w:
                    self.window=target_w
                    self.window_changes.append((self.now,old_w,target_w))
                    self.min_window=min(self.min_window,target_w)
                    self.max_window=max(self.max_window,target_w)
                self.freshness_decisions.append({'time_ms':self.now,'from_R':r,
                        'to_R':target_r,'from_W':old_w,'to_W':target_w,
                        **decision})
                if can_move and target_r!=r:
                    old,new=('rollout','trainer') if target_r<r else ('trainer','rollout')
                    idle=[w for w in self.role_workers(old) if w.status=='idle']
                    if idle:
                        w=idle[0]
                        w.status='switch'
                        w.switch_to=new
                        self.migration_in_progress=True
                        self.migrations+=1
                        self.last_joint_move_ms=self.now
                        self.moves.append((self.now,old,new,w.wid))
                        self.push(self.now+self.s.switch_cost_ms,'switch_done',w.wid)
        self.push(self.now+self.s.observation_interval_ms,'slow_tick',None)

    def record_timeline(self):
        self.timeline.append({
            'time_s':round(self.now/1000,3),
            'rollout_workers':len(self.role_workers('rollout')),
            'trainer_workers':len(self.role_workers('trainer')),
            'rollout_busy':sum(w.status=='rollout' for w in self.workers),
            'trainer_busy':sum(w.status=='train' for w in self.workers),
            'migration_workers':sum(w.status=='switch' for w in self.workers),
            'queue_length':len(self.queue),
            'pending_jobs':len(self.pending),
            'outstanding':self.inflight+len(self.queue),
            'aimd_window':self.window if self.window is not None else '',
            'accepted':self.trained,
            'rejected':self.rejected,
            'policy_version':self.version,
        })

    def finished(self):
        return (self.released == self.total_jobs and not self.pending
                and not self.queue and self.inflight == 0
                and (self.trained + self.rejected == self.total_jobs)
                and not any(w.status == 'train' for w in self.workers))

    def run(self):
        if not self.total_jobs:
            raise ValueError('At least one offered job is required')
        max_events = 5_000_000
        for event_number in range(max_events):
            if not self.events:
                raise RuntimeError('Deadlock: event queue exhausted with unfinished jobs')
            at, _, kind, payload = heappop(self.events)
            self.advance(at)
            if kind == 'release':
                for jid in payload:
                    self.pending.append(jid)
                    self.released += 1
            elif kind == 'rollout_done':
                w = self.workers[payload]
                assert w.status == 'rollout'
                j = self.jobs[w.assigned]
                j['finished_rollout_ms'] = self.now
                self.recent_rollout_ms.append(j['duration_ms'])
                j['generation_lag'] = self.version - j['policy_version']
                self.queue.append(w.assigned)
                self.inflight -= 1
                self.completed_rollouts += 1
                w.status = 'idle'
                w.assigned = None
            elif kind == 'train_done':
                w = self.workers[payload]
                completed_training = self.jobs[w.assigned]
                self.recent_train_ms.append(completed_training.get('train_ms', self.s.train_ms))
                assert w.status == 'train'
                w.status = 'idle'
                w.assigned = None
                self.trained += 1
                self.accepted_since_version += 1
                if self.accepted_since_version >= self.s.update_every:
                    self.version += 1
                    self.accepted_since_version = 0
            elif kind == 'fast_tick':
                self.fast_tick()
            elif kind == 'slow_tick':
                if self.migration_enabled:
                    self.slow_tick()
            elif kind == 'sample_tick':
                self.record_timeline()
                self.push(self.now+self.sample_interval_ms, 'sample_tick', None)
            elif kind == 'switch_done':
                w = self.workers[payload]
                assert w.status == 'switch'
                self.migration_completions.append((self.now, w.role, w.switch_to, w.wid))
                w.role = w.switch_to
                w.switch_to = None
                w.status = 'idle'
                self.migration_in_progress = False
            else:
                raise ValueError(f'Unknown event: {kind}')
            # Training is always dispatched before further generation. Every
            # event, including completed migration, can unblock deferred jobs.
            self.dispatch_train()
            self.dispatch_rollout()
            if self.finished():
                break
        else:
            raise RuntimeError(f'Experiment exceeded {max_events} events')
        if self.collect_timeline and (not self.timeline or self.timeline[-1]['time_s'] != round(self.now/1000,3)):
            self.record_timeline()
        makespan = max(self.now, 0.001)
        capacity = self.s.total_workers * makespan
        accounted = (self.busy_roll_ms + self.busy_train_ms + self.idle_roll_ms
                     + self.idle_train_ms + self.migration_ms)
        if abs(capacity - accounted) > 1e-5 * max(1.0, capacity):
            raise AssertionError(f'Capacity conservation failed: {capacity} vs {accounted}')
        assert self.completed_rollouts == self.total_jobs
        assert self.trained + self.rejected == self.total_jobs
        assert abs(self.accepted_generated_ms + self.rejected_generated_ms - self.busy_roll_ms) < 1e-4 * capacity
        gen_total = self.busy_roll_ms
        out = {
            'mode': self.mode,
            'rollout_workers_initial': self.initial_rollout_workers,
            'jobs': self.total_jobs,
            'accepted': self.trained,
            'rejected': self.rejected,
            'makespan_s': round(makespan / 1000, 4),
            'accepted_per_s': round(self.trained * 1000 / makespan, 4),
            'p95_queue_wait_s': round(pct(self.queue_waits,95) / 1000, 4),
            'p95_release_to_train_s': round(pct(self.release_to_admission,95)/1000,4),
            'p95_pre_generation_wait_s': round(pct(self.pre_generation_waits,95)/1000,4),
            'mean_lag_accepted': round(mean(self.accepted_lags),4) if self.accepted_lags else 0.0,
            'p95_lag_accepted': pct(self.accepted_lags, 95),
            'p95_lag_all': pct(self.all_dequeued_lags, 95),
            'accepted_lag_le1_pct':round(100*sum(v<=1 for v in self.accepted_lags)/len(self.accepted_lags),3) if self.accepted_lags else 0.0,
            'accepted_lag_gt1_count':sum(v>1 for v in self.accepted_lags),
            'p95_generation_lag_accepted':pct(self.accepted_generation_lags,95),
            'p95_waiting_lag_accepted':pct(self.accepted_waiting_lags,95),
            'mean_generation_lag_accepted':round(mean(self.accepted_generation_lags),4) if self.accepted_generation_lags else 0.0,
            'mean_waiting_lag_accepted':round(mean(self.accepted_waiting_lags),4) if self.accepted_waiting_lags else 0.0,
            'lag_gt1_generation_count':self.accepted_lag2_causes['generation'],
            'lag_gt1_waiting_count':self.accepted_lag2_causes['waiting'],
            'lag_gt1_both_count':self.accepted_lag2_causes['both'],
            'mean_generation_lag': round(mean(self.generation_lags),4) if self.generation_lags else 0.0,
            'mean_waiting_lag': round(mean(self.waiting_lags),4) if self.waiting_lags else 0.0,
            'wasted_rollout_pct': round(100 * self.rejected_generated_ms / gen_total, 3) if gen_total else 0,
            'rejected_rollout_worker_s': round(self.rejected_generated_ms/1000,4),
            'accepted_rollout_worker_s': round(self.accepted_generated_ms/1000,4),
            'rollout_idle_worker_s': round(self.idle_roll_ms/1000,4),
            'trainer_busy_worker_s': round(self.busy_train_ms/1000,4),
            'trainer_idle_worker_s': round(self.idle_train_ms/1000,4),
            'migration_worker_s': round(self.migration_ms/1000,4),
            'overall_useful_worker_util_pct': round(100 * (self.accepted_generated_ms + self.busy_train_ms)/capacity,3),
            'migration_count': self.migrations,
            'direct_decisions': len(self.direct_decisions),
            'migration_first_s':round(self.moves[0][0]/1000,3) if self.moves else '',
            'migration_last_complete_s':round(self.migration_completions[-1][0]/1000,3) if self.migration_completions else '',
            'min_window': self.min_window,
            'max_window': self.max_window,
            'max_queue': self.max_queue,
            'max_outstanding': self.max_outstanding,
            'rejection_rate_pct': round(100*self.rejected/self.total_jobs,3),
            'total_capacity_worker_s': round(capacity/1000,4),
            'initial_fixed_cap': self.original_fixed_cap,
        }
        # Stored for diagnostics, no extra access to future jobs by policies.
        out['window_changes'] = len(self.window_changes)
        self.summary = out
        return out


def simulate(jobs, mode, *, rollout_workers=4, settings=Settings(), fixed_cap=None,
             collect_timeline=False):
    x = Experiment(jobs,mode,rollout_workers=rollout_workers,
                   settings=settings,fixed_cap=fixed_cap,
                   collect_timeline=collect_timeline)
    out = x.run()
    return out
