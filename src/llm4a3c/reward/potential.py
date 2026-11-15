"""Potential-function reward shaping driven by LLM-proposed sub-goals
(Section 3.4.3, Eqs. 26-27, Algorithm 4).

phi(s) = sum_k subgoal_k(s)
F(s', s) = gamma * phi(s') - phi(s)
r' = r + F(s', s)

Sub-goals are named, signed contributions to the potential function
(e.g. "minimize machine idle time" -> negative of idle-machine count).
The LLM module (Section 3.4.3) selects a subset of `SUBGOAL_LIBRARY`
entries (or proposes new ones, validated against this same signature)
to build phi(s) for the current training iteration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from problems.simulation import DispatchRecord, Simulator

SubgoalFn = Callable[[Simulator, DispatchRecord], float]


def subgoal_minimize_machine_idle(sim: Simulator, decision: DispatchRecord) -> float:
    idle = sum(max(0.0, sim.t - f) for f in sim.machine_free_at)
    return -idle


def subgoal_reduce_tardiness_ratio(sim: Simulator, decision: DispatchRecord) -> float:
    n = max(1, len(sim.unfinished_jobs()) + sum(1 for c in sim.completion_time if c is not None))
    return -sim.total_tardiness() / n


def subgoal_increase_machine_availability(sim: Simulator, decision: DispatchRecord) -> float:
    idle = sum(1 for f in sim.machine_free_at if f <= sim.t)
    return float(idle) / max(1, sim.instance.n_machines)


def subgoal_balance_machine_load(sim: Simulator, decision: DispatchRecord) -> float:
    loads = sim.machine_free_at
    if not loads:
        return 0.0
    mean_load = sum(loads) / len(loads)
    variance = sum((l - mean_load) ** 2 for l in loads) / len(loads)
    return -(variance ** 0.5)


def subgoal_prioritize_urgent_jobs(sim: Simulator, decision: DispatchRecord) -> float:
    due_date = float(sim.instance.due_dates[decision.job])
    slack = due_date - sim.t
    return -max(0.0, -slack)  # penalize negative slack (already overdue)


def subgoal_increase_worker_availability(sim: Simulator, decision: DispatchRecord) -> float:
    if sim.worker_free_at is None:
        return 0.0
    idle = sum(1 for f in sim.worker_free_at if f <= sim.t)
    return float(idle) / max(1, sim.instance.n_workers)


SUBGOAL_LIBRARY: dict[str, SubgoalFn] = {
    "minimize_machine_idle_time": subgoal_minimize_machine_idle,
    "reduce_tardiness_proportion": subgoal_reduce_tardiness_ratio,
    "increase_machine_availability": subgoal_increase_machine_availability,
    "balance_machine_load": subgoal_balance_machine_load,
    "prioritize_urgent_jobs": subgoal_prioritize_urgent_jobs,
    "increase_worker_availability": subgoal_increase_worker_availability,
}

SUBGOAL_DESCRIPTIONS: dict[str, str] = {
    "minimize_machine_idle_time": "Penalize total idle time accumulated across machines.",
    "reduce_tardiness_proportion": "Penalize tardiness normalized by number of jobs seen so far.",
    "increase_machine_availability": "Reward having more machines currently idle/free.",
    "balance_machine_load": "Penalize uneven load (variance of machine free-times).",
    "prioritize_urgent_jobs": "Penalize dispatching jobs that are already past due.",
    "increase_worker_availability": "(FJSP-W) Reward having more workers currently idle/free.",
}


@dataclass
class PotentialShaper:
    subgoal_names: list[str]
    weights: dict[str, float] = field(default_factory=dict)
    gamma: float = 0.95
    _prev_phi: float | None = None

    def __post_init__(self) -> None:
        unknown = [s for s in self.subgoal_names if s not in SUBGOAL_LIBRARY]
        if unknown:
            raise ValueError(f"Unknown sub-goal(s) {unknown}; known: {sorted(SUBGOAL_LIBRARY)}")
        if not self.weights:
            self.weights = {s: 1.0 for s in self.subgoal_names}

    def reset(self) -> None:
        self._prev_phi = None

    def phi(self, sim: Simulator, decision: DispatchRecord) -> float:
        return sum(
            self.weights.get(name, 1.0) * SUBGOAL_LIBRARY[name](sim, decision)
            for name in self.subgoal_names
        )

    def shape(self, sim_after: Simulator, decision: DispatchRecord, base_reward: float) -> float:
        """Returns r' = r + F(s', s) (Eq. 27), updating internal phi(s) cache."""
        phi_next = self.phi(sim_after, decision)
        phi_prev = self._prev_phi if self._prev_phi is not None else phi_next
        f_shaping = self.gamma * phi_next - phi_prev
        self._prev_phi = phi_next
        return base_reward + f_shaping

    def with_subgoals(self, names: list[str], weights: dict[str, float] | None = None) -> "PotentialShaper":
        return PotentialShaper(subgoal_names=list(names), weights=weights or {}, gamma=self.gamma)
