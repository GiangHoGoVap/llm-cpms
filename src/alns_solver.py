from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from alns import ALNS, State
from alns.accept import HillClimbing
from alns.select import RandomSelect
from alns.stop import MaxIterations

from util import evaluation


@dataclass
class ScheduleResult:
    makespan: float
    sequence: list[int]
    machines: list[int]
    workers: list[int]
    start_times: list[int]


def _build_feasible_machine_worker_pairs(durations: np.ndarray) -> list[list[tuple[int, int]]]:
    n_ops, n_machines, n_workers = durations.shape
    pairs: list[list[tuple[int, int]]] = []
    for op in range(n_ops):
        feasible: list[tuple[int, int]] = []
        for machine in range(n_machines):
            for worker in range(n_workers):
                if durations[op, machine, worker] > 0:
                    feasible.append((machine, worker))
        if not feasible:
            raise ValueError(f"Operation {op} has no feasible (machine, worker) assignment")
        pairs.append(feasible)
    return pairs


def _repair_assignments(machines: list[int], workers: list[int], feasible_pairs: list[list[tuple[int, int]]], rng: np.random.Generator) -> tuple[list[int], list[int]]:
    for op in range(len(feasible_pairs)):
        m = machines[op]
        w = workers[op]
        if (m, w) not in feasible_pairs[op]:
            replacement = feasible_pairs[op][rng.integers(0, len(feasible_pairs[op]))]
            machines[op], workers[op] = replacement
    return machines, workers


class FJSSPWState(State):
    def __init__(self, sequence: list[int], machines: list[int], workers: list[int], durations: np.ndarray, feasible_pairs: list[list[tuple[int, int]]]) -> None:
        self.sequence = sequence
        self.machines = machines
        self.workers = workers
        self._durations = durations
        self._feasible_pairs = feasible_pairs
        self._objective_cache: float | None = None

    def copy(self) -> "FJSSPWState":
        return FJSSPWState(sequence=list(self.sequence), machines=list(self.machines), workers=list(self.workers), durations=self._durations, feasible_pairs=self._feasible_pairs)

    def objective(self) -> float:
        if self._objective_cache is not None:
            return self._objective_cache

        try:
            start_times, machines, workers = evaluation.translate(self.sequence, self.machines, self.workers, self._durations)
            self._objective_cache = float(evaluation.makespan(start_times, machines, workers, self._durations))
        except Exception:
            self._objective_cache = 1e12
        return self._objective_cache


def _destroy_swap_sequence(state: FJSSPWState, rng: np.random.Generator) -> FJSSPWState:
    candidate = state.copy()
    n_ops = len(candidate.sequence)
    n_swaps = max(1, n_ops // 10)
    for _ in range(n_swaps):
        i = int(rng.integers(0, n_ops))
        j = int(rng.integers(0, n_ops))
        candidate.sequence[i], candidate.sequence[j] = candidate.sequence[j], candidate.sequence[i]
    return candidate


def _destroy_reassign_subset(state: FJSSPWState, rng: np.random.Generator) -> FJSSPWState:
    candidate = state.copy()
    n_ops = len(candidate.machines)
    n_change = max(1, n_ops // 8)
    ops = rng.choice(n_ops, size=n_change, replace=False)
    for op in ops:
        options = candidate._feasible_pairs[int(op)]
        m, w = options[int(rng.integers(0, len(options)))]
        candidate.machines[int(op)] = m
        candidate.workers[int(op)] = w
    return candidate


def _repair_random_feasible(state: FJSSPWState, rng: np.random.Generator) -> FJSSPWState:
    candidate = state.copy()
    candidate.machines, candidate.workers = _repair_assignments(candidate.machines, candidate.workers, candidate._feasible_pairs, rng)
    return candidate


def _repair_greedy_duration(state: FJSSPWState, rng: np.random.Generator) -> FJSSPWState:
    del rng
    candidate = state.copy()
    for op, options in enumerate(candidate._feasible_pairs):
        best = min(options, key=lambda pair: candidate._durations[op, pair[0], pair[1]])
        if candidate._durations[op, candidate.machines[op], candidate.workers[op]] <= 0:
            candidate.machines[op], candidate.workers[op] = best
    return candidate


def solve_instance(encoding: Any, n_iterations: int = 2000, seed: int | None = 1) -> ScheduleResult:
    durations = encoding.durations()
    n_ops = encoding.n_operations()
    base_sequence = list(encoding.job_sequence())
    feasible_pairs = _build_feasible_machine_worker_pairs(durations)

    rng = np.random.default_rng(seed)

    # Random feasible initialization.
    machines = [0] * n_ops
    workers = [0] * n_ops
    for op in range(n_ops):
        m, w = feasible_pairs[op][int(rng.integers(0, len(feasible_pairs[op])))]
        machines[op] = m
        workers[op] = w

    initial = FJSSPWState(sequence=base_sequence, machines=machines, workers=workers, durations=durations, feasible_pairs=feasible_pairs)

    alns = ALNS(rng)
    alns.add_destroy_operator(_destroy_swap_sequence)
    alns.add_destroy_operator(_destroy_reassign_subset)
    alns.add_repair_operator(_repair_random_feasible)
    alns.add_repair_operator(_repair_greedy_duration)

    result = alns.iterate(initial_solution=initial, op_select=RandomSelect(2, 2), accept=HillClimbing(), stop=MaxIterations(n_iterations))
    best: FJSSPWState = result.best_state
    start_times, machines, workers = evaluation.translate(best.sequence, best.machines, best.workers, durations)
    cmax = float(evaluation.makespan(start_times, machines, workers, durations))

    return ScheduleResult(makespan=cmax, sequence=list(best.sequence), machines=list(machines), workers=list(workers), start_times=list(start_times))
