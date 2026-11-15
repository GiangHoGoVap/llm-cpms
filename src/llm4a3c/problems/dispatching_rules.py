"""Dispatching primitive rules (DPR-1..DPR-6, Eqs 13-19) and the
combined Hybrid Scheduling Rule (HSR) action space (Section 3.2.2 /
Fig. 3) of Hong & Li (2026).

Job-selection rules (JS): DPR-1..DPR-4
Machine-selection rules (MS): DPR-5..DPR-6

For FJSP-W we add a Worker-Selection rule set (WSR) mirroring the MS
rules (shortest processing time / longest idle time), giving an
extended action space of |JS| x |MS| x |WSR| combinations. This is a
natural extension the paper does not need (single-resource FJSP) but
is required once a worker dimension is introduced.

All rules operate on a `DecisionContext`, a lightweight snapshot of
the simulator state at a decision epoch (see `rl/env.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence

import numpy as np


@dataclass
class DecisionContext:
    """Snapshot passed to dispatching rules at a decision epoch.

    All arrays are indexed by *unfinished* job ids (`candidate_jobs`).
    """

    t: int  # decision-step clock, tau_sys(t) = t (Eq. 11)
    candidate_jobs: list[int]
    due_dates: dict[int, float]  # d_i
    remaining_proc_time: dict[int, float]  # RP_i
    tardiness_now: dict[int, float]  # max(0, c_i_est - d_i) using c_i_est = t + RP_i
    current_op_machine_times: dict[int, dict[int, float]]  # job -> {machine: p_ijk}
    machine_idle_time: dict[int, float]  # I_k(t)
    machine_free_at: dict[int, float]
    # FJSP-W only:
    current_op_pair_times: dict[int, dict[tuple[int, int], float]] | None = None
    worker_idle_time: dict[int, float] | None = None
    worker_free_at: dict[int, float] | None = None


# ---------------------------------------------------------------------------
# Job-selection rules (DPR-1..DPR-4), Eqs. 13-17
# ---------------------------------------------------------------------------

def dpr1_edd_or_max_tardiness(ctx: DecisionContext) -> int:
    """DPR-1: earliest due date if nothing is (estimated) late, else the
    job with the largest estimated tardiness (Eqs. 13-14)."""
    delayed = [j for j in ctx.candidate_jobs if ctx.tardiness_now[j] > 0]
    if not delayed:
        return min(ctx.candidate_jobs, key=lambda j: ctx.due_dates[j])
    return max(delayed, key=lambda j: ctx.tardiness_now[j])


def dpr2_min_slack(ctx: DecisionContext) -> int:
    """DPR-2: minimum slack (d_i - t) - RP_i, i.e. highest delay risk
    first (Eq. 15)."""
    return min(
        ctx.candidate_jobs,
        key=lambda j: (ctx.due_dates[j] - ctx.t) - ctx.remaining_proc_time[j],
    )


def dpr3_spt(ctx: DecisionContext) -> int:
    """DPR-3: shortest (summed feasible) processing time for the
    current operation (Eq. 16)."""
    return min(
        ctx.candidate_jobs,
        key=lambda j: sum(ctx.current_op_machine_times[j].values()),
    )


def dpr4_critical_ratio(ctx: DecisionContext) -> int:
    """DPR-4: critical ratio (d_i - t) / RP_i (Eq. 17)."""
    def cr(j: int) -> float:
        rp = ctx.remaining_proc_time[j] if ctx.remaining_proc_time[j] > 0 else 1e-6
        return (ctx.due_dates[j] - ctx.t) / rp

    return min(ctx.candidate_jobs, key=cr)


JS_RULES: list[Callable[[DecisionContext], int]] = [
    dpr1_edd_or_max_tardiness,
    dpr2_min_slack,
    dpr3_spt,
    dpr4_critical_ratio,
]

# ---------------------------------------------------------------------------
# Machine-selection rules (DPR-5..DPR-6), Eqs. 18-19
# ---------------------------------------------------------------------------

def dpr5_shortest_machine(ctx: DecisionContext, job: int) -> int:
    """DPR-5: machine with the shortest processing time (Eq. 18)."""
    times = ctx.current_op_machine_times[job]
    return min(times, key=lambda m: times[m])


def dpr6_longest_idle_machine(ctx: DecisionContext, job: int) -> int:
    """DPR-6: machine with the longest idle time; falls back to the
    first feasible machine if none is idle (Eq. 19)."""
    feasible = list(ctx.current_op_machine_times[job].keys())
    idle_feasible = {m: ctx.machine_idle_time.get(m, 0.0) for m in feasible}
    if any(v > 0 for v in idle_feasible.values()):
        return max(idle_feasible, key=idle_feasible.get)
    return feasible[0]


MS_RULES: list[Callable[[DecisionContext, int], int]] = [
    dpr5_shortest_machine,
    dpr6_longest_idle_machine,
]

# ---------------------------------------------------------------------------
# Worker-selection rules (FJSP-W extension, mirrors DPR-5/6)
# ---------------------------------------------------------------------------

def wsr1_shortest_worker(ctx: DecisionContext, job: int, machine: int) -> int:
    pair_times = ctx.current_op_pair_times[job]
    candidates = {w: t for (m, w), t in pair_times.items() if m == machine}
    return min(candidates, key=lambda w: candidates[w])


def wsr2_longest_idle_worker(ctx: DecisionContext, job: int, machine: int) -> int:
    pair_times = ctx.current_op_pair_times[job]
    candidates = [w for (m, w) in pair_times if m == machine]
    idle = {w: ctx.worker_idle_time.get(w, 0.0) for w in candidates}
    if any(v > 0 for v in idle.values()):
        return max(idle, key=idle.get)
    return candidates[0]


WS_RULES: list[Callable[[DecisionContext, int, int], int]] = [
    wsr1_shortest_worker,
    wsr2_longest_idle_worker,
]


# ---------------------------------------------------------------------------
# Hybrid Scheduling Rules (HSR): the RL action space
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HybridRule:
    """One entry of the action space: an (JS, MS[, WS]) combination."""

    index: int
    js_index: int
    ms_index: int
    ws_index: int | None = None

    def select(self, ctx: DecisionContext) -> tuple[int, int, int | None]:
        job = JS_RULES[self.js_index](ctx)
        machine = MS_RULES[self.ms_index](ctx, job)
        worker = None
        if self.ws_index is not None:
            worker = WS_RULES[self.ws_index](ctx, job, machine)
        return job, machine, worker


def build_hsr_action_space(worker_flexible: bool = False) -> list[HybridRule]:
    """8 HSR combos for FJSP (4 JS x 2 MS, Fig. 3); 16 for FJSP-W
    (4 JS x 2 MS x 2 WS)."""
    combos = []
    idx = 0
    ws_range: Sequence[int | None] = range(len(WS_RULES)) if worker_flexible else [None]
    for js_i, ms_i, ws_i in product(range(len(JS_RULES)), range(len(MS_RULES)), ws_range):
        combos.append(HybridRule(index=idx, js_index=js_i, ms_index=ms_i, ws_index=ws_i))
        idx += 1
    return combos
