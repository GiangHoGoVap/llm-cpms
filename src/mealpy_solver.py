from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable

import numpy as np

from src.pymoo_solver import _decode_candidate
from util.evaluation import makespan, translate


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


def _objective_from_vector(x: np.ndarray, durations: np.ndarray, job_sequence: list[int], feasible_pairs: list[list[tuple[int, int]]]) -> float:
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    sequence, machines, workers = _decode_candidate(x, job_sequence, feasible_pairs)
    try:
        start_times, machines, workers = translate(sequence, machines, workers, durations)
        return float(makespan(start_times, machines, workers, durations))
    except Exception:
        return 1e12


def _import_class(path: str) -> type[Any] | None:
    try:
        module_path, class_name = path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except Exception:
        return None


def _resolve_mealpy_optimizer(method: str) -> type[Any]:
    method_upper = method.upper()
    candidates: dict[str, list[str]] = {
        "SA": ["mealpy.physics_based.SA.OriginalSA", "mealpy.SA.OriginalSA"],
        "TS": ["mealpy.math_based.TS.OriginalTS", "mealpy.TS.OriginalTS"],
        "HC": ["mealpy.math_based.HC.OriginalHC", "mealpy.HC.OriginalHC"],
    }
    if method_upper not in candidates:
        supported = ", ".join(sorted(candidates.keys()))
        raise ValueError(f"Unsupported mealpy method '{method}'. Supported: {supported}")

    for candidate in candidates[method_upper]:
        klass = _import_class(candidate)
        if klass is not None:
            return klass

    raise RuntimeError(f"Could not resolve MEALPY optimizer for method '{method}'. Install/upgrade mealpy and verify the optimizer class exists for your version.")


def _construct_mealpy_problem(dim: int, obj_func: Callable[[np.ndarray], float]) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from mealpy import FloatVar  # type: ignore

        bounds = FloatVar(lb=(0.0,) * dim, ub=(1.0,) * dim, name="x")
        new_api = {"obj_func": obj_func, "bounds": bounds, "minmax": "min", "log_to": None, "max_early_stop": 30}
    except Exception:
        new_api = {"obj_func": obj_func, "lb": [0.0] * dim, "ub": [1.0] * dim, "minmax": "min", "log_to": None, "max_early_stop": 30}

    old_api = {"fit_func": obj_func, "lb": [0.0] * dim, "ub": [1.0] * dim, "minmax": "min", "log_to": None, "max_early_stop": 30}
    return new_api, old_api


def _build_optimizer(optimizer_cls: type[Any], epoch: int, pop_size: int) -> Any:
    sig = inspect.signature(optimizer_cls)
    kwargs: dict[str, Any] = {}
    if "epoch" in sig.parameters:
        kwargs["epoch"] = epoch
    if "pop_size" in sig.parameters:
        kwargs["pop_size"] = pop_size
    return optimizer_cls(**kwargs)


def _extract_best_fitness(model: Any, best_result: Any) -> float:
    if best_result is not None:
        if hasattr(best_result, "target") and hasattr(best_result.target, "fitness"):
            return float(best_result.target.fitness)
        if isinstance(best_result, (tuple, list)) and len(best_result) >= 2:
            return float(best_result[1])

    if hasattr(model, "g_best") and hasattr(model.g_best, "target") and hasattr(model.g_best.target, "fitness"):
        return float(model.g_best.target.fitness)

    raise RuntimeError("Unable to extract best fitness from MEALPY result")


def solve_instance(encoding: Any, method: str, epoch: int, pop_size: int, seed: int) -> float:
    durations = encoding.durations()
    job_sequence = list(encoding.job_sequence())
    feasible_pairs = _build_feasible_machine_worker_pairs(durations)
    dim = 2 * len(job_sequence)

    def objective(x: np.ndarray) -> float:
        return _objective_from_vector(x, durations, job_sequence, feasible_pairs)

    optimizer_cls = _resolve_mealpy_optimizer(method)
    model = _build_optimizer(optimizer_cls, epoch=epoch, pop_size=pop_size)
    problem_new, problem_old = _construct_mealpy_problem(dim, objective)

    best_result = None
    try:
        best_result = model.solve(problem_new, seed=seed)
    except TypeError:
        try:
            best_result = model.solve(problem_new)
        except Exception:
            best_result = model.solve(problem_old)
    except Exception:
        best_result = model.solve(problem_old)

    return _extract_best_fitness(model, best_result)
