"""Transparent admission and reallocation policies for CDA5106 Project 2.

These are *simplified* independent mechanisms, not implementations of DynaRL.
All decisions use observed state (never future trajectory durations).
"""
from dataclasses import dataclass
from math import floor, ceil
from statistics import mean


@dataclass(frozen=True)
class Settings:
    control_interval_ms: int = 200
    observation_interval_ms: int = 1000
    sustained_windows: int = 2
    queue_wait_target_ms: int = 200
    queue_target_versions: float | None = None  # optional post-hoc controller tuning
    additive_increase: int = 1
    multiplicative_decrease: float = 0.5
    rejection_threshold: float = 0.10
    trainer_idle_threshold: float = 0.05
    utilization_low: float = 0.20
    underused_worker_fraction: float = 0.50
    window_min: int = 1
    window_max: int = 16
    switch_cost_ms: int = 2000
    max_staleness: int = 4
    update_every: int = 4
    train_ms: int = 95
    total_workers: int = 8
    # Exploratory, globally joint freshness-aware planner (separate mode).
    freshness_weight: float = 0.30
    stale_weight: float = 0.50
    joint_min_gain: float = 0.02
    joint_horizon_ms: int = 20000
    joint_window_slack: int = 2
    joint_cooldown_ms: int = 4000
    joint_floor_window_to_rollouts: bool = False
    joint_min_capacity_fraction: float = 0.0

    def validate(self):
        assert self.total_workers >= 2
        assert self.train_ms > 0 and self.update_every >= 1
        assert self.control_interval_ms > 0 and self.observation_interval_ms > 0
        assert self.sustained_windows >= 1 and self.switch_cost_ms >= 0
        assert 0 < self.multiplicative_decrease < 1
        assert self.additive_increase >= 1
        assert 1 <= self.window_min <= self.window_max
        assert self.max_staleness >= 0
        assert self.freshness_weight >= 0 and self.stale_weight >= 0
        assert 0 <= self.joint_min_gain < 1
        assert self.joint_horizon_ms > 0 and self.joint_window_slack >= 0
        assert self.joint_cooldown_ms >= 0
        assert 0 <= self.joint_min_capacity_fraction <= 1
        assert self.queue_target_versions is None or self.queue_target_versions > 0


def queue_target(trainer_workers: int, settings: Settings) -> int:
    """Little's law: estimated trainer admission rate times desired queue delay."""
    from math import ceil
    if settings.queue_target_versions is not None:
        # At update_every accepted admissions per model version, cap the
        # completed-trajectory backlog in policy-version equivalents.
        # This is a proxy only: generation can itself accrue policy lag.
        return max(1, ceil(settings.queue_target_versions * settings.update_every))
    return max(1, ceil(trainer_workers * settings.queue_wait_target_ms / settings.train_ms))


def aimd_step(window: int, queued: int, rejected: int, dequeued: int,
              trainer_idle_fraction: float, trainer_workers: int,
              settings: Settings) -> int:
    rejection_fraction = (rejected / dequeued) if dequeued else 0.0
    if queued > queue_target(trainer_workers, settings) or rejection_fraction > settings.rejection_threshold:
        return max(settings.window_min, floor(window * settings.multiplicative_decrease))
    if queued == 0 and trainer_idle_fraction > settings.trainer_idle_threshold:
        return min(settings.window_max, window + settings.additive_increase)
    return window


def eligible_donor(role: str, underused: int, count: int, settings: Settings) -> bool:
    """Symmetric low-utilization rule used for DynaRL-*inspired* reallocation.

    A strictly greater-than-50%-underused rule requires two of three workers
    (not one of two) to be underused, avoiding one-worker thrashing.
    """
    return count > 1 and underused / count > settings.underused_worker_fraction


def coordinated_choice(rollout_workers: int, trainer_workers: int, window: int,
                       recent_rollout_ms: float | None, queued: int,
                       settings: Settings, min_predicted_gain: float = 0.02):
    """Cost-gated one-worker migration, explicitly informed by AIMD's W and queue.

    The instantaneous throughput proxy is min(rollout generation capacity,
    trainer capacity); rollout capacity is bounded by the shared outstanding
    window. It uses ONLY prior completed rollouts, never future job durations.
    The two controllers thus exchange state directly, unlike 'joint'.

    Returns (donor_role, receiver_role, details), or None. The estimate ignores
    staleness/lag and should be treated as an engineering heuristic, not proof
    of realized gains. Additional queue-pressure guard prevents feeding an
    already-congested trainer queue with even more rollout workers.
    """
    if recent_rollout_ms is None or recent_rollout_ms <= 0:
        return None
    if window is None or window <= 0:
        return None
    n=rollout_workers+trainer_workers
    if n != settings.total_workers:
        # A worker may be in migration; only decide when all workers are stable.
        return None
    gen_rate=1000.0/recent_rollout_ms
    train_rate=1000.0/settings.train_ms
    def capacity(r):
        return min(min(r,window)*gen_rate,(n-r)*train_rate)
    current=capacity(rollout_workers)
    if current <= 0:
        return None
    possibilities=[]
    q_target=queue_target(trainer_workers,settings)
    if rollout_workers>1:
        r=rollout_workers-1
        future=capacity(r)
        possibilities.append((future-current,'rollout','trainer',r))
    # Queue congestion is an explicit controller state: do not grow the
    # generation stage while queued work already exceeds the trainer target.
    if trainer_workers>1 and queued<=q_target:
        r=rollout_workers+1
        future=capacity(r)
        possibilities.append((future-current,'trainer','rollout',r))
    if not possibilities:
        return None
    gain,old,new,target=max(possibilities,key=lambda z:z[0])
    # Cost-aware guard: a migration loses switch_cost_ms of one worker's
    # capacity. Amortize it across at least ten observation intervals.
    horizon_ms=max(10*settings.observation_interval_ms, 5*settings.switch_cost_ms)
    amortized_switch_penalty=(settings.switch_cost_ms/horizon_ms)*current/n
    threshold=min_predicted_gain*current+amortized_switch_penalty
    if gain<=threshold:
        return None
    return old,new,dict(predicted_current_per_s=round(current,4),
                        predicted_after_per_s=round(current+gain,4),
                        expected_gain_per_s=round(gain,4),
                        excess_rollout_workers=max(0,rollout_workers-window),
                        queued=queued,window=window,target_rollout_workers=target,
                        estimated_rollout_ms=round(recent_rollout_ms,3))


# ----- Exploratory unified planner; not the preregistered AIMD mechanism -----
def predict_joint_candidate(rollout_workers: int, window: int,
                            durations_ms: list[float], settings: Settings,
                            *, existing_queue: int = 0) -> dict:
    """Predict *accepted*, not raw, trajectories per second and freshness.

    Deterministic service-rate and version-cadence proxy, NOT a ground-truth
    model or a real quality measure. A rollout starts with the current policy;
    policy versions advance every `update_every` accepted training finishes.
    Fractional lag approximations use random alignment to version boundaries.
    Uses only the caller-supplied *past completed* duration samples.
    """
    if not durations_ms or min(durations_ms) <= 0:
        raise ValueError('Need positive observed rollout durations')
    n = settings.total_workers
    if not 1 <= rollout_workers < n or not settings.window_min <= window <= settings.window_max:
        raise ValueError('Invalid candidate')
    t = n - rollout_workers
    sample_mean = mean(durations_ms)
    rollout_rate = 1000 * min(rollout_workers, window) / sample_mean
    training_rate = 1000 * t / settings.train_ms
    raw = min(rollout_rate, training_rate)
    # The outstanding cap bounds queued + in-flight, excluding training jobs.
    # Expected queue wait is set to zero when rollout cannot saturate training.
    # If generation exceeds training, the window can accumulate a backlog.
    backlog = max(0.0, window - min(rollout_workers, window))
    if rollout_rate <= training_rate:
        backlog = 0.0
    # Current queue pressure matters, but only partially: a moved worker may
    # drain it in the next control interval. Avoid modeling it as permanent.
    backlog = max(backlog, max(0.0, existing_queue - t) * 0.25)
    wait_ms = 1000.0 * backlog / max(training_rate, 1e-6)
    # Fixed point for acceptance: stale fraction depends on update frequency.
    # A rate can only grow as the estimate of usable trajectories grows.
    accepted_rate = raw
    fresh_frac = 1.0
    stale_frac = 0.0
    for _ in range(4):
        versions_per_ms = accepted_rate / (1000.0 * settings.update_every)
        lag_est = [d * versions_per_ms + wait_ms * versions_per_ms for d in durations_ms]
        # Probability of integer lag <= threshold under a uniform phase offset.
        def frac_le(limit):
            return sum(max(0.0, min(1.0, (limit + 1) - lag)) for lag in lag_est) / len(lag_est)
        fresh_frac = frac_le(1)
        stale_frac = 1.0 - frac_le(settings.max_staleness)
        accepted_rate = raw * (1.0 - stale_frac)
    return dict(raw_rate=raw, accepted_rate=accepted_rate,
                fresh_le1_frac=fresh_frac, stale_frac=stale_frac,
                predicted_queue_wait_ms=wait_ms, mean_rollout_ms=sample_mean,
                expected_version_interval_ms=1000*settings.update_every/max(accepted_rate,1e-6))


def joint_freshness_choice(rollout_workers: int, window: int,
                           observed_durations_ms: list[float], queued: int,
                           settings: Settings, *, allow_migrate: bool = True) -> dict | None:
    """Choose W *and* a one-worker role change by a shared objective.

    For any fixed worker split, all candidate windows are examined. Also
    compares one-step transfers in both directions, subject to cooldown.
    Objective: predicted accepted TPS - weighted lag/staleness penalties -
    amortized migration cost. This heuristic intentionally exposes a Pareto
    tradeoff; no controller can guarantee p95 lag <= 1 on every workload.
    """
    if not observed_durations_ms:
        return None
    n=settings.total_workers
    candidates=[rollout_workers]
    if allow_migrate:
        if rollout_workers>1: candidates.append(rollout_workers-1)
        if rollout_workers<n-1: candidates.append(rollout_workers+1)
    # Including all W in the legal range makes the policy genuinely joint.
    # Finer control avoids AIMD's coarse half-window oscillation.
    def windows_for(r):
        lo=max(settings.window_min,r) if settings.joint_floor_window_to_rollouts else settings.window_min
        return range(lo,settings.window_max+1)
    def evaluate(r,w):
        m=predict_joint_candidate(r,w,observed_durations_ms,settings,existing_queue=queued)
        utility=m['accepted_rate']*(1-settings.freshness_weight*(1-m['fresh_le1_frac'])
                                    -settings.stale_weight*m['stale_frac'])
        utility-=m['accepted_rate']*0.002*max(0,w-r) # discourage needless queues
        if r!=rollout_workers:
            # Pay one worker's opportunity cost while switching roles.
            horizon=max(settings.joint_horizon_ms,settings.switch_cost_ms+1)
            utility-=m['accepted_rate']*settings.switch_cost_ms/(n*horizon)
        return utility,m
    current_score,current_metrics=evaluate(rollout_workers,window)
    evaluated=[(current_score,rollout_workers,window,current_metrics)]
    for r in candidates:
        for w in windows_for(r):
            val,met=evaluate(r,w)
            evaluated.append((val,r,w,met))
    best_possible=max(v[3]['accepted_rate'] for v in evaluated)
    eligible=[v for v in evaluated if v[3]['accepted_rate']>=
              settings.joint_min_capacity_fraction*best_possible-1.e-9]
    score,new_r,new_w,metrics=max(eligible,key=lambda v:v[0])
    current_below_floor=current_metrics['accepted_rate'] < settings.joint_min_capacity_fraction*best_possible-1.e-9
    # Do not spend migration cost for a predicted marginal improvement.
    if new_r!=rollout_workers:
        unchanged_w_best=max(evaluate(rollout_workers,w)[0] for w in windows_for(rollout_workers))
        if (not current_below_floor and score < unchanged_w_best + settings.joint_min_gain*max(1,current_metrics['accepted_rate'])):
            new_r=rollout_workers
            score,new_w,metrics=max((evaluate(new_r,w)[0],w,evaluate(new_r,w)[1]) for w in windows_for(rollout_workers))
    return dict(rollout_workers=new_r, window=new_w,
                predicted_accepted_rate=metrics['accepted_rate'],
                predicted_fresh_le1_pct=100*metrics['fresh_le1_frac'],
                predicted_stale_pct=100*metrics['stale_frac'],
                predicted_queue_wait_ms=metrics['predicted_queue_wait_ms'],
                objective=score, prev_objective=current_score)
