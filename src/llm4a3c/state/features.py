"""State feature registry, mirroring Eqs. (4)-(12) of Hong & Li (2026).

Every feature is a function `f(sim, decision) -> float`, where `sim` is
a `problems.simulation.Simulator` snapshot taken *after* a dispatch
(i.e. representing s_{t+1}) and `decision` is the `DispatchRecord` that
produced it (used for "current job" quantities such as D_cur(t)).

The registry is deliberately open-ended: the LLM-driven definition
refinement module (Section 3.4.2) adds new callables here at runtime
(after validating them against a safelist of derivable quantities) so
new state vectors can be assembled without touching the DRL code.
"""
from __future__ import annotations

from typing import Callable

from problems.simulation import DispatchRecord, Simulator

FeatureFn = Callable[[Simulator, DispatchRecord], float]


def n_rem(sim: Simulator, decision: DispatchRecord) -> float:
    """N_rem(t): number of unfinished jobs (Eq. 4)."""
    return float(len(sim.unfinished_jobs()))


def tau_tard(sim: Simulator, decision: DispatchRecord) -> float:
    """tau_tard(t): total (estimated) tardiness across all jobs (Eq. 5)."""
    return float(sim.total_tardiness())


def d_cur(sim: Simulator, decision: DispatchRecord) -> float:
    """D_cur(t): due date of the job selected at this decision (Eq. 6)."""
    return float(sim.instance.due_dates[decision.job])


def p_rem(sim: Simulator, decision: DispatchRecord) -> float:
    """P_rem(t): average remaining processing time over unfinished jobs (Eq. 7)."""
    unfinished = sim.unfinished_jobs()
    if not unfinished:
        return 0.0
    return float(sum(sim.remaining_proc_time(i) for i in unfinished) / len(unfinished))


def d_avg(sim: Simulator, decision: DispatchRecord) -> float:
    """D_avg(t): average due date of unfinished jobs (Eq. 8)."""
    unfinished = sim.unfinished_jobs()
    if not unfinished:
        return 0.0
    return float(sum(sim.instance.due_dates[i] for i in unfinished) / len(unfinished))


def d_min(sim: Simulator, decision: DispatchRecord) -> float:
    """D_min(t): earliest due date among unfinished jobs (Eq. 9)."""
    unfinished = sim.unfinished_jobs()
    if not unfinished:
        return 0.0
    return float(min(sim.instance.due_dates[i] for i in unfinished))


def p_min(sim: Simulator, decision: DispatchRecord) -> float:
    """P_min(t): shortest processing time among feasible machines for
    the operation that was just dispatched (Eq. 10)."""
    op = sim.instance.jobs[decision.job][decision.op_index]
    return float(op.shortest_time())


def tau_sys(sim: Simulator, decision: DispatchRecord) -> float:
    """tau_sys(t) = t (Eq. 11)."""
    return float(sim.t)


# --- Additional / auxiliary features the LLM may propose (validated
# against this same signature) -------------------------------------------

def o_rem(sim: Simulator, decision: DispatchRecord) -> float:
    """O_rem(t) (Eq. 25 in the ablation study): average processing time
    per remaining *operation* of unfinished jobs."""
    unfinished = sim.unfinished_jobs()
    if not unfinished:
        return 0.0
    total_ops = 0
    total_time = 0.0
    for i in unfinished:
        for j in range(sim.op_ptr[i], len(sim.instance.jobs[i])):
            total_time += sim._avg_time(i, j)
            total_ops += 1
    return float(total_time / total_ops) if total_ops else 0.0


def tau_late(sim: Simulator, decision: DispatchRecord) -> float:
    """tau_late(t): tardiness of jobs already late but not yet
    completed (ablation study, Eq. 26)."""
    unfinished = sim.unfinished_jobs()
    return float(
        sum(max(0.0, sim.estimated_completion(i) - sim.instance.due_dates[i]) for i in unfinished)
    )


def m_idle(sim: Simulator, decision: DispatchRecord) -> float:
    """Number of currently idle machines."""
    return float(sum(1 for f in sim.machine_free_at if f <= sim.t))


def m_util(sim: Simulator, decision: DispatchRecord) -> float:
    """Overall machine utilisation rate."""
    if sim.t == 0:
        return 0.0
    busy = sum(min(f, sim.t) for f in sim.machine_free_at)
    return float(busy / (sim.t * sim.instance.n_machines))


def w_idle(sim: Simulator, decision: DispatchRecord) -> float:
    """FJSP-W only: number of currently idle workers."""
    if sim.worker_free_at is None:
        return 0.0
    return float(sum(1 for f in sim.worker_free_at if f <= sim.t))


def w_util(sim: Simulator, decision: DispatchRecord) -> float:
    """FJSP-W only: overall worker utilisation rate."""
    if sim.worker_free_at is None or sim.t == 0:
        return 0.0
    busy = sum(min(f, sim.t) for f in sim.worker_free_at)
    return float(busy / (sim.t * sim.instance.n_workers))


# Feature descriptions handed to the LLM as the "feasible state list" (Fig. 4).
FEATURE_REGISTRY: dict[str, FeatureFn] = {
    "n_rem": n_rem,
    "tau_tard": tau_tard,
    "d_cur": d_cur,
    "p_rem": p_rem,
    "d_avg": d_avg,
    "d_min": d_min,
    "p_min": p_min,
    "tau_sys": tau_sys,
    "o_rem": o_rem,
    "tau_late": tau_late,
    "m_idle": m_idle,
    "m_util": m_util,
    "w_idle": w_idle,
    "w_util": w_util,
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "n_rem": "Number of unfinished jobs at time t.",
    "tau_tard": "Total (estimated) tardiness across all jobs at time t.",
    "d_cur": "Due date of the job selected at the current decision.",
    "p_rem": "Average remaining processing time of unfinished jobs.",
    "d_avg": "Average due date among unfinished jobs.",
    "d_min": "Earliest due date among unfinished jobs.",
    "p_min": "Processing time actually incurred by the last dispatch.",
    "tau_sys": "Current decision-step clock (t).",
    "o_rem": "Average processing time per remaining operation of unfinished jobs.",
    "tau_late": "Tardiness contributed only by jobs already late.",
    "m_idle": "Number of currently idle machines.",
    "m_util": "Overall machine utilisation rate.",
    "w_idle": "(FJSP-W) Number of currently idle workers.",
    "w_util": "(FJSP-W) Overall worker utilisation rate.",
}

DEFAULT_STATE_VARS = [
    "n_rem",
    "tau_tard",
    "d_cur",
    "p_rem",
    "d_avg",
    "d_min",
    "p_min",
    "tau_sys",
]
