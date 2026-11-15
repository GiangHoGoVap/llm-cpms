from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize

from util import evaluation


@dataclass
class ScheduleResult:
    makespan: float
    sequence: list[int]
    machines: list[int]
    workers: list[int]
    start_times: list[int]


def _build_operation_bounds(job_sequence: list[int]) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(job_sequence) + 1):
        if i == len(job_sequence) or job_sequence[i] != job_sequence[i - 1]:
            bounds.append((start, i))
            start = i
    return bounds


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


def _decode_candidate(x: np.ndarray, base_job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]]) -> tuple[list[int], list[int], list[int]]:
    n_ops = len(base_job_tokens)
    priorities = x[:n_ops]
    assignment_selector = x[n_ops:]

    order = np.argsort(priorities)
    sequence = [base_job_tokens[idx] for idx in order]

    machines = [0] * n_ops
    workers = [0] * n_ops
    for op in range(n_ops):
        options = feasible_pairs[op]
        # Map [0, 1] into option index robustly, including boundary values.
        raw = float(assignment_selector[op])
        clipped = min(max(raw, 0.0), 1.0)
        option_index = min(int(clipped * len(options)), len(options) - 1)
        m, w = options[option_index]
        machines[op] = m
        workers[op] = w

    return sequence, machines, workers


class PymooFJSSPWProblem(ElementwiseProblem):
    def __init__(self, durations: np.ndarray, job_sequence: list[int]) -> None:
        self._durations = durations
        self._base_job_tokens = list(job_sequence)
        self._feasible_pairs = _build_feasible_machine_worker_pairs(durations)
        self._job_bounds = _build_operation_bounds(job_sequence)
        n_ops = len(job_sequence)
        super().__init__(n_var=2 * n_ops, n_obj=1, n_constr=0, xl=0.0, xu=1.0)

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        sequence, machines, workers = _decode_candidate(x, self._base_job_tokens, self._feasible_pairs)

        try:
            start_times, machines, workers = evaluation.translate(sequence, machines, workers, self._durations)
            cmax = float(evaluation.makespan(start_times, machines, workers, self._durations))
        except Exception:
            cmax = 1e12

        out["F"] = [cmax]


def create_algorithm(name: str, pop_size: int = 100) -> Any:
    name_lower = name.lower()
    if name_lower == "ga":
        return GA(pop_size=pop_size)
    if name_lower == "de":
        return DE(pop_size=pop_size)
    if name_lower == "pso":
        return PSO(pop_size=pop_size)
    raise ValueError(f"Unsupported pymoo algorithm '{name}'. Supported: ga, de, pso")


def solve_instance(encoding: Any, algorithm_name: str = "ga", n_gen: int = 200, pop_size: int = 100, seed: int | None = 1) -> ScheduleResult:
    durations = encoding.durations()
    job_sequence = encoding.job_sequence()

    problem = PymooFJSSPWProblem(durations=durations, job_sequence=job_sequence)
    algorithm = create_algorithm(algorithm_name, pop_size=pop_size)
    result = minimize(problem, algorithm, termination=("n_gen", n_gen), seed=seed, verbose=False)

    x = result.X
    if x is None:
        raise RuntimeError("pymoo failed to produce a solution")

    sequence, machines, workers = _decode_candidate(x, list(job_sequence), problem._feasible_pairs)
    start_times, machines, workers = evaluation.translate(sequence, machines, workers, durations)
    cmax = float(evaluation.makespan(start_times, machines, workers, durations))

    return ScheduleResult(makespan=cmax, sequence=sequence, machines=machines, workers=workers, start_times=start_times)
