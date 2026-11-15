from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

import numpy as np


@dataclass
class ScheduleResult:
    makespan: float
    sequence: list[int]
    machines: list[int]
    workers: list[int]
    start_times: list[int]


def _ensure_llm4a3c_import_path() -> None:
    llm4a3c_root = Path(__file__).resolve().parent / "llm4a3c"
    path_str = str(llm4a3c_root)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _build_instance_from_encoding(encoding: Any, name: str = "benchmark_instance") -> Any:
    _ensure_llm4a3c_import_path()
    from problems.instance import FJSPWInstance, WorkerOperation

    durations = np.asarray(encoding.durations(), dtype=int)
    job_sequence = [int(job) for job in list(encoding.job_sequence()) if job is not None]
    if durations.ndim != 3:
        raise ValueError("LLM4A3C solver expects worker-style 3D durations")
    if len(job_sequence) != durations.shape[0]:
        raise ValueError("job_sequence and durations operation count mismatch")

    unique_jobs = sorted(set(job_sequence))
    job_map = {job: idx for idx, job in enumerate(unique_jobs)}
    n_jobs = len(unique_jobs)
    n_machines = int(durations.shape[1])
    n_workers = int(durations.shape[2])

    jobs: list[list[Any]] = [[] for _ in range(n_jobs)]
    per_job_op_idx = {mapped_job: 0 for mapped_job in range(n_jobs)}

    for op in range(durations.shape[0]):
        mapped_job = job_map[job_sequence[op]]
        op_idx = per_job_op_idx[mapped_job]
        per_job_op_idx[mapped_job] += 1

        pair_times: dict[tuple[int, int], float] = {}
        machine_times: dict[int, float] = {}
        for machine in range(n_machines):
            best_on_machine: float | None = None
            for worker in range(n_workers):
                value = int(durations[op, machine, worker])
                if value > 0:
                    pair_times[(machine, worker)] = float(value)
                    if best_on_machine is None or value < best_on_machine:
                        best_on_machine = float(value)
            if best_on_machine is not None:
                machine_times[machine] = best_on_machine

        if not pair_times:
            raise ValueError(f"Operation {op} has no feasible machine-worker assignment")

        jobs[mapped_job].append(
            WorkerOperation(
                job=mapped_job,
                op_index=op_idx,
                machine_times=machine_times,
                pair_times=pair_times,
            )
        )

    # Synthetic due dates for benchmark instances that do not provide them.
    due_dates = np.zeros(n_jobs)
    for job in range(n_jobs):
        avg_total = 0.0
        for op in jobs[job]:
            avg_total += float(np.mean(list(op.machine_times.values())))
        due_dates[job] = 1.5 * avg_total

    return FJSPWInstance(
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_workers=n_workers,
        jobs=jobs,
        due_dates=due_dates,
        name=name,
    )


def solve_instance(encoding: Any, n_iterations: int = 5, episodes_per_iteration: int = 10, use_llm: bool = True, ollama_model: str = "llama3.2", ollama_host: str = "http://localhost:11434", seed: int = 1, instance_name: str = "benchmark_instance") -> ScheduleResult:
    _ensure_llm4a3c_import_path()

    try:
        from llm.ollama_client import OllamaClient, OllamaConfig
        from rl.a3c import A3CConfig
        from state import DEFAULT_STATE_VARS
        from training.orchestrator import LLM4A3COrchestrator
    except ImportError as exc:
        raise ImportError(
            "LLM4A3C dependencies are missing. Install requirements from src/llm4a3c/requirements.txt "
            "(at least torch and ollama) before using --include-llm4a3c."
        ) from exc

    instance = _build_instance_from_encoding(encoding, name=instance_name)
    ollama = OllamaClient(OllamaConfig(model=ollama_model, host=ollama_host))

    orchestrator = LLM4A3COrchestrator(
        instances=[instance],
        problem_name="FJSSP-W benchmark",
        a3c_config=A3CConfig(n_parallel_envs=1),
        ollama=ollama,
        episodes_per_iteration=episodes_per_iteration,
        use_llm=use_llm,
    )

    # Keep worker-aware features active from the first iteration.
    orchestrator.state_vars = list(DEFAULT_STATE_VARS) + ["w_idle", "w_util"]
    orchestrator._apply_new_definitions(orchestrator.state_vars, orchestrator.sub_goals, orchestrator.sub_goal_weights)

    logs = orchestrator.run(n_iterations=n_iterations)
    if not logs:
        raise RuntimeError("LLM4A3C produced no training logs")

    best_makespan = float("inf")
    for log in logs:
        for ep in log.episode_stats:
            best_makespan = min(best_makespan, float(ep.makespan))

    if not np.isfinite(best_makespan):
        raise RuntimeError("LLM4A3C did not produce a finite makespan")

    return ScheduleResult(makespan=best_makespan, sequence=[], machines=[], workers=[], start_times=[])
