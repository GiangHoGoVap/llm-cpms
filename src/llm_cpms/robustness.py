"""Risk-aware evaluation under worker/machine uncertainty.

Wraps the benchmark's own Monte-Carlo simulator (``util.graph.run_n_simulations``
and ``util.uncertainty.create_uncertainty_vector``) so a fixed schedule can be
scored by how it performs when processing times (and optionally machine
breakdowns / worker unavailabilities) deviate from their nominal values,
instead of only by nominal makespan.

The simulator reconstructs the job/machine/worker precedence graph from
``(start_times, end_times, machines, workers, job_tokens)`` and replays it
with randomized durations; job_tokens must be the structural per-operation
job ids (``DecodedSchedule``'s own indexing), not the execution-order
``sequence``.

``random`` (the stdlib module, not ``numpy``) is the RNG used internally by
``util.graph``/``util.uncertainty``. Its global state is saved and restored
around every call here so this module never perturbs randomness used
elsewhere in the same process (e.g. ``util.greedy_solver``).
"""

from __future__ import annotations

import random as _random
from dataclasses import dataclass, field

import numpy as np

from src.llm_cpms.schedule import DecodedSchedule
from util.graph import run_n_simulations
from util.uncertainty import create_uncertainty_vector


@dataclass
class RobustConfig:
    n_simulations: int = 30
    uncertainty_factor: float = 10.0
    uncertainty_offset: float = 1.0
    uncertainty_source: str = "worker"  # "worker" or "machine"
    machine_breakdowns: bool = False
    worker_unavailabilities: bool = False
    risk_z: float = 1.0  # risk-aversion coefficient in mean + z * stdev
    n_elites: int = 5


@dataclass
class RobustResult:
    mean: float
    stdev: float
    ratio: float  # mean / nominal makespan
    score: float  # risk-adjusted: mean + risk_z * stdev
    samples: list[float] = field(default_factory=list)


def _with_seeded_random(seed: int, fn):
    """Run ``fn`` under a temporary, restorable global ``random`` seed."""
    state = _random.getstate()
    try:
        _random.seed(seed)
        return fn()
    finally:
        _random.setstate(state)


def build_uncertainty_vector(durations: np.ndarray, cfg: RobustConfig, seed: int) -> list[list[float]]:
    """Sample one noise profile per worker (or machine), held fixed across evaluations."""
    n_required = int(durations.shape[2]) if cfg.uncertainty_source == "worker" else int(durations.shape[1])
    return _with_seeded_random(seed, lambda: create_uncertainty_vector(n_required, factor=cfg.uncertainty_factor, offset=cfg.uncertainty_offset))


def robust_score(sched: DecodedSchedule, job_tokens: list[int], durations: np.ndarray, uncertainty_vector: list[list[float]], cfg: RobustConfig, seed: int, include_samples: bool = False) -> RobustResult:
    """Monte-Carlo risk score for a decoded schedule under a fixed uncertainty profile."""

    def _run():
        return run_n_simulations(
            list(sched.start_times),
            list(sched.end_times),
            list(sched.machines),
            list(sched.workers),
            job_tokens,
            durations,
            uncertainty_vector,
            cfg.n_simulations,
            uncertainty_source=cfg.uncertainty_source,
            processing_times=True,
            machine_breakdowns=cfg.machine_breakdowns,
            worker_unavailabilites=cfg.worker_unavailabilities,
        )

    samples, mean, stdev, ratio = _with_seeded_random(seed, _run)
    score = float(mean) + cfg.risk_z * float(stdev)
    return RobustResult(mean=float(mean), stdev=float(stdev), ratio=float(ratio), score=score, samples=list(samples) if include_samples else [])
