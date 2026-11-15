from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ScheduleResult:
    makespan: float
    sequence: list[int]
    machines: list[int]
    workers: list[int]
    start_times: list[int]


def _build_job_operations(job_sequence: list[int]) -> dict[int, list[int]]:
    jobs: dict[int, list[int]] = {}
    for op, job in enumerate(job_sequence):
        jobs.setdefault(int(job), []).append(op)
    return jobs


def _build_feasible_machine_worker_pairs(durations: np.ndarray) -> list[list[tuple[int, int, int]]]:
    n_ops, n_machines, n_workers = durations.shape
    pairs: list[list[tuple[int, int, int]]] = []
    for op in range(n_ops):
        feasible: list[tuple[int, int, int]] = []
        for machine in range(n_machines):
            for worker in range(n_workers):
                duration = int(durations[op, machine, worker])
                if duration > 0:
                    feasible.append((machine, worker, duration))
        if not feasible:
            raise ValueError(f"Operation {op} has no feasible (machine, worker) assignment")
        pairs.append(feasible)
    return pairs


def solve_instance(encoding: Any, time_limit_s: float = 30.0, num_workers: int = 8, seed: int | None = 1) -> ScheduleResult:
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise ImportError("OR-Tools is not installed. Install with: pip install ortools") from exc

    durations = np.asarray(encoding.durations(), dtype=int)
    job_sequence = [int(job) for job in list(encoding.job_sequence())]
    n_ops = len(job_sequence)
    if n_ops == 0:
        raise ValueError("Encoding has no operations")

    feasible_pairs = _build_feasible_machine_worker_pairs(durations)
    job_operations = _build_job_operations(job_sequence)

    horizon = 0
    for op in range(n_ops):
        horizon += max(duration for _, _, duration in feasible_pairs[op])

    model = cp_model.CpModel()

    start_vars: list[Any] = [model.new_int_var(0, horizon, f"start_{op}") for op in range(n_ops)]
    end_vars: list[Any] = [model.new_int_var(0, horizon, f"end_{op}") for op in range(n_ops)]

    presence_vars: dict[tuple[int, int], Any] = {}
    alt_start_vars: dict[tuple[int, int], Any] = {}
    alt_end_vars: dict[tuple[int, int], Any] = {}

    machine_intervals: dict[int, list[Any]] = {}
    worker_intervals: dict[int, list[Any]] = {}

    for op in range(n_ops):
        choices: list[Any] = []
        for alt, (machine, worker, duration) in enumerate(feasible_pairs[op]):
            present = model.new_bool_var(f"x_{op}_{alt}")
            alt_start = model.new_int_var(0, horizon, f"start_{op}_{alt}")
            alt_end = model.new_int_var(0, horizon, f"end_{op}_{alt}")
            interval = model.new_optional_interval_var(alt_start, duration, alt_end, present, f"iv_{op}_{alt}")

            presence_vars[(op, alt)] = present
            alt_start_vars[(op, alt)] = alt_start
            alt_end_vars[(op, alt)] = alt_end

            model.add(start_vars[op] == alt_start).only_enforce_if(present)
            model.add(end_vars[op] == alt_end).only_enforce_if(present)

            machine_intervals.setdefault(machine, []).append(interval)
            worker_intervals.setdefault(worker, []).append(interval)
            choices.append(present)

        model.add_exactly_one(choices)

    for intervals in machine_intervals.values():
        model.add_no_overlap(intervals)
    for intervals in worker_intervals.values():
        model.add_no_overlap(intervals)

    for ops in job_operations.values():
        for i in range(1, len(ops)):
            model.add(start_vars[ops[i]] >= end_vars[ops[i - 1]])

    makespan_var = model.new_int_var(0, horizon, "makespan")
    model.add_max_equality(makespan_var, end_vars)
    model.minimize(makespan_var)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)
    if seed is not None:
        solver.parameters.random_seed = int(seed)

    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("OR-Tools CP-SAT did not find a feasible solution")

    machines = [0] * n_ops
    workers = [0] * n_ops
    start_times = [0] * n_ops
    for op in range(n_ops):
        start_times[op] = int(solver.value(start_vars[op]))
        selected = False
        for alt, (machine, worker, _duration) in enumerate(feasible_pairs[op]):
            if solver.boolean_value(presence_vars[(op, alt)]):
                machines[op] = machine
                workers[op] = worker
                selected = True
                break
        if not selected:
            raise RuntimeError(f"No assignment selected for operation {op}")

    sequence = [job for _, job in sorted(((start_times[op], job_sequence[op]) for op in range(n_ops)), key=lambda x: x[0])]
    makespan = float(solver.value(makespan_var))

    return ScheduleResult(makespan=makespan, sequence=sequence, machines=machines, workers=workers, start_times=start_times)
