"""Deterministic offered-work traces with explicit external release timestamps.

No future durations are provided to a policy. All mechanisms see the same jobs.
"""
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Workload:
    name: str
    release_rate_s: float
    duration_short_ms: int
    duration_long_ms: int
    phase_ms: int
    phases: int
    seed: int


def generate(name: str, seed: int, *, phase_ms: int = 120_000,
             phases: int = 4, release_rate_s: float = 75.0) -> list[dict]:
    """Create time-varying traces, without adversarial decisions based on policies.

    Stationary traces use all-short or all-long durations. Alternating switches
    phase duration distribution on clock boundaries (starts short, then long).
    Two-point heavy-tailed mixtures approximate short / long trajectory jobs.
    """
    if name not in ('trainer_constrained', 'rollout_constrained', 'alternating'):
        raise ValueError(f'Unknown regime: {name}')
    rng = random.Random(seed)
    interval_ms = 1000.0 / release_rate_s
    horizon = phase_ms * phases
    jobs = []
    t = 0.0
    while t < horizon:
        phase = int(t // phase_ms)
        if name == 'trainer_constrained':
            is_short = True
        elif name == 'rollout_constrained':
            is_short = False
        else:
            is_short = (phase % 2 == 0)
        # Fast/slow means are ~65/640 ms. An occasional long job appears in
        # each phase so the tail behaviour is not hidden by constant durations.
        if is_short:
            duration = rng.randint(35, 60) if rng.random() < 0.92 else rng.randint(170, 420)
        else:
            duration = rng.randint(450, 750) if rng.random() < 0.92 else rng.randint(850, 1300)
        jobs.append({
            'id': len(jobs), 'release_ms': round(t, 3),
            'duration_ms': duration, 'tokens': max(8, int(duration * 0.45)),
            'phase': phase,
        })
        t += interval_ms
    return jobs


def original_lab3_jobs(path=None) -> list[dict]:
    """Unmodified Lab 3 rollout durations/tokens, with all work offered at t=0.

    Lab 3 starts workers at t=0 and immediately draws the next job as one
    completes.  Adding release_ms=0 preserves that same offered-work model.
    """
    import json
    from pathlib import Path
    if path is None:
        path = Path(__file__).resolve().parent / 'lab3_original' / 'rollout_jobs.json'
    original = json.loads(Path(path).read_text())
    return [dict(job, release_ms=0.0, phase=0) for job in original]


def phase_shifted_lab3(seed: int, *, phase_ms: int = 20_000,
                       phases: int = 4, release_rate_s: float = 20.0,
                       fast_scale: float = 0.45, slow_scale: float = 5.0) -> list[dict]:
    """Optional extension built ONLY from the 72 supplied Lab 3 jobs.

    Repeat their exact order and tokens.  Only two changes model a shifting
    bottleneck: offer jobs continuously, and alternate per-job duration scales.
    This is NOT the original workload and must be labelled as modified.
    The random seed changes the starting position in the 72-job cycle, but
    remains fully reproducible; no future jobs are visible to controllers.
    """
    if phase_ms <= 0 or phases <= 0 or release_rate_s <= 0:
        raise ValueError('positive phases, phase_ms and release_rate_s required')
    if fast_scale <= 0 or slow_scale <= 0:
        raise ValueError('duration scales must be positive')
    orig = original_lab3_jobs()
    rng = random.Random(seed)
    start = rng.randrange(len(orig))
    rate_ms = 1000.0 / release_rate_s
    horizon = phase_ms * phases
    jobs = []
    t = 0.0
    while t < horizon:
        phase = min(phases - 1, int(t // phase_ms))
        base = orig[(start + len(jobs)) % len(orig)]
        scale = fast_scale if phase % 2 == 0 else slow_scale
        jobs.append(dict(id=len(jobs), release_ms=round(t,3),
                         duration_ms=max(1,int(round(base['duration_ms'] * scale))),
                         tokens=base['tokens'], phase=phase,
                         lab3_source_job_id=base['id']))
        t += rate_ms
    return jobs
