"""LLM-CPMS: LLM-guided cooperative memetic search for FJSP-W.

A genetic algorithm over job-priority / machine-worker random keys is paired
with semantic local-search neighborhoods (``src.llm_cpms.operators``) derived
from critical-path analysis (``src.llm_cpms.schedule``), optional CP-SAT
large neighborhood search, and a high-level controller that picks which
operator to apply each iteration. The controller is either an LLM (via
Ollama), a reward-adaptive heuristic, or a random baseline
(``controller_mode``); it only selects from a fixed operator library and
never generates schedules directly.

Expects ``encoding.durations()`` as an ``[n_ops, n_machines, n_workers]``
array and ``encoding.job_sequence()`` mapping each operation to its job, the
same interfaces used by ``src.pymoo_solver``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests

from src.pymoo_solver import _build_feasible_machine_worker_pairs
from src.llm_cpms.operators import (
    ALL_OPERATORS,
    HAS_ORTOOLS,
    LOCAL_OPERATORS,
    OP_COUPLED_RELIEF,
    OP_CP_LNS,
    OP_CRITICAL_PAIR,
    OP_CRITICAL_SWAP,
    OP_DESTROY_REPAIR,
    OP_MACHINE_RELIEF,
    OP_WORKER_RELIEF,
    _apply_local_operator,
    _cp_lns_refine,
    _gaussian_mutation,
    _tournament_pick,
    _uniform_segment_crossover,
)
from src.llm_cpms.schedule import (
    CriticalGraph,
    DecodedSchedule,
    ScheduleResult,
    _build_critical_graph,
    _criticality_scores,
    _cv,
    _decode_schedule,
    _evaluate_batch,
    _heuristic_assignment_keys,
    _make_initial_population,
    _population_diversity,
)
from src.llm_cpms.robustness import RobustConfig, build_uncertainty_vector, robust_score

__all__ = [
    "ScheduleResult",
    "SolverConfig",
    "solve_instance",
    "solve_llm_cpms",
    "solve_adaptive_no_llm",
    "solve_random_controller",
]


@dataclass
class SolverConfig:
    # Main evolutionary budget
    n_iterations: int = 10
    generations_per_iteration: int = 20
    pop_size: int = 80

    # Population composition / selection
    elite_frac: float = 0.10
    immigrant_frac: float = 0.06
    tournament_k: int = 3
    crossover_prob: float = 0.65
    mutation_prob: float = 0.16
    mutation_sigma: float = 0.055

    # Exploitation
    elite_local_search_frac: float = 0.35
    local_search_trials: int = 8
    neighborhood_candidates: int = 8

    # Adaptive behavior
    stagnation_patience: int = 2
    controller_exploration: float = 0.15  # epsilon for reward controller
    reward_decay: float = 0.90

    # CP-LNS
    use_cp_lns: bool = True
    cp_lns_time_limit: float = 2.0
    cp_lns_destroy_frac: float = 0.18
    cp_lns_min_destroy: int = 5
    cp_lns_stagnation_trigger: int = 2

    # LLM controller
    use_llm: bool = True
    ollama_model: str = "llama3.2"
    ollama_host: str = "http://localhost:11434"
    ollama_temperature: float = 0.20
    ollama_timeout: float = 120.0
    llm_every_iterations: int = 1

    seed: int = 1


@dataclass
class SearchDecision:
    operator: str
    strength: float = 0.15
    mode: str = "intensification"
    target: str = "critical"
    source: str = "adaptive"


@dataclass
class OperatorStats:
    calls: int = 0
    successes: int = 0
    cumulative_reward: float = 0.0
    ema_reward: float = 0.0
    best_gain: float = 0.0

    def update(self, gain: float, decay: float) -> None:
        self.calls += 1
        if gain > 1e-12:
            self.successes += 1
            self.best_gain = max(self.best_gain, float(gain))
        self.cumulative_reward += float(gain)
        self.ema_reward = decay * self.ema_reward + (1.0 - decay) * float(gain)

    @property
    def success_rate(self) -> float:
        return self.successes / max(1, self.calls)


# Ollama interface
@dataclass
class OllamaConfig:
    model: str = "llama3.2"
    host: str = "http://localhost:11434"
    temperature: float = 0.20
    timeout: float = 120.0


class OllamaClient:
    def __init__(self, config: OllamaConfig):
        self.cfg = config

    def is_reachable(self) -> bool:
        try:
            r = requests.get(f"{self.cfg.host}/api/tags", timeout=3.0)
            return bool(r.ok)
        except requests.RequestException:
            return False

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.cfg.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": self.cfg.temperature},
        }
        r = requests.post(f"{self.cfg.host}/api/generate", json=payload, timeout=self.cfg.timeout)
        r.raise_for_status()
        body = r.json()
        return json.loads(body.get("response", "{}"))


# Worker-pool plumbing: per-process context set once by the pool initializer so the (large) problem data is not re-pickled for every task.
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], n_machines: int, n_workers: int) -> None:
    _WORKER_CTX.update(durations=durations, job_tokens=job_tokens, feasible_pairs=feasible_pairs, n_machines=n_machines, n_workers=n_workers)


def _worker_eval_chunk(chunk: np.ndarray) -> np.ndarray:
    c = _WORKER_CTX
    return _evaluate_batch(chunk, c["durations"], c["job_tokens"], c["feasible_pairs"])


def _run_refine(task: tuple[str, np.ndarray, int, int, float, float, int, float], c: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    operator, x, n_candidates, seed, strength, cp_time, cp_min_destroy, cp_frac = task
    if operator == OP_CP_LNS:
        return _cp_lns_refine(x, c["durations"], c["job_tokens"], c["feasible_pairs"], c["n_machines"], c["n_workers"], cp_time, strength if strength > 0 else cp_frac, cp_min_destroy, seed=seed)
    return _apply_local_operator(operator, x, c["durations"], c["job_tokens"], c["feasible_pairs"], c["n_machines"], c["n_workers"], np.random.default_rng(seed), n_candidates=n_candidates, strength=strength)


def _worker_refine(task: tuple[str, np.ndarray, int, int, float, float, int, float]) -> tuple[np.ndarray, float, float]:
    return _run_refine(task, _WORKER_CTX)


def _make_pool(n_jobs: int, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], n_machines: int, n_workers: int) -> ProcessPoolExecutor | None:
    if n_jobs <= 1:
        return None
    try:
        return ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(durations, job_tokens, feasible_pairs, n_machines, n_workers))
    except Exception:
        return None


def _evaluate_population(pop: np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], executor: ProcessPoolExecutor | None = None, n_chunks: int = 1) -> np.ndarray:
    """Evaluate all rows of ``pop``; spread chunks over ``executor`` when given."""
    pop = np.asarray(pop, dtype=float)
    if executor is not None and n_chunks > 1 and len(pop) >= 2 * n_chunks:
        try:
            chunks = np.array_split(pop, n_chunks)
            return np.concatenate(list(executor.map(_worker_eval_chunk, chunks))).astype(float)
        except Exception:
            pass
    return _evaluate_batch(pop, durations, job_tokens, feasible_pairs)


# Controller context
def _context_dict(sched: DecodedSchedule, graph: CriticalGraph, pop: np.ndarray, fitness: np.ndarray, feasible_pairs: list[list[tuple[int, int]]], operator_stats: dict[str, OperatorStats], stagnation: int, robust_result: Any | None = None) -> dict[str, Any]:
    scores = _criticality_scores(sched, graph, feasible_pairs)
    critical_rank = np.argsort(scores)[::-1][: min(12, len(scores))]
    ctx = {
        "best_makespan": float(np.min(fitness)),
        "mean_makespan": float(np.mean(fitness)),
        "fitness_std": float(np.std(fitness)),
        "population_diversity": _population_diversity(pop),
        "stagnation_iterations": int(stagnation),
        "n_critical_ops": int(len(graph.critical_ops)),
        "critical_ops": [int(i) for i in graph.critical_ops[:20]],
        "top_criticality_ops": [int(i) for i in critical_rank],
        "bottleneck_machine": graph.bottleneck_machine,
        "bottleneck_worker": graph.bottleneck_worker,
        "machine_load": [float(v) for v in graph.machine_load.tolist()],
        "worker_load": [float(v) for v in graph.worker_load.tolist()],
        "machine_load_cv": _cv(graph.machine_load),
        "worker_load_cv": _cv(graph.worker_load),
        "critical_machine_blocks": graph.machine_blocks[:8],
        "critical_worker_blocks": graph.worker_blocks[:8],
        "operator_history": {
            name: {
                "calls": st.calls,
                "success_rate": st.success_rate,
                "ema_reward": st.ema_reward,
                "best_gain": st.best_gain,
            }
            for name, st in operator_stats.items()
        },
    }
    if robust_result is not None:
        ctx["robust_ratio"] = float(robust_result.ratio)
        ctx["robust_stdev"] = float(robust_result.stdev)
        ctx["robust_score"] = float(robust_result.score)
    return ctx

# Adaptive / LLM controller
def _adaptive_decision(context: dict[str, Any], stats: dict[str, OperatorStats], rng: np.random.Generator, epsilon: float, allow_cp: bool) -> SearchDecision:
    valid = LOCAL_OPERATORS + ([OP_CP_LNS] if allow_cp else [])

    # Exploration.
    if rng.random() < epsilon:
        op = valid[int(rng.integers(0, len(valid)))]
        return SearchDecision(operator=op, strength=0.18, mode="exploration", source="adaptive")

    # Context-sensitive priors + learned EMA rewards.
    mcv = float(context.get("machine_load_cv", 0.0))
    wcv = float(context.get("worker_load_cv", 0.0))
    stagnation = int(context.get("stagnation_iterations", 0))
    diversity = float(context.get("population_diversity", 0.0))

    priors = {op: 0.0 for op in valid}
    priors[OP_CRITICAL_SWAP] = 0.10
    priors[OP_CRITICAL_PAIR] = 0.12
    priors[OP_MACHINE_RELIEF] = 0.40 * mcv
    priors[OP_WORKER_RELIEF] = 0.40 * wcv
    priors[OP_COUPLED_RELIEF] = 0.25 * (mcv + wcv)
    priors[OP_DESTROY_REPAIR] = 0.20 * stagnation + max(0.0, 0.06 - diversity)
    if allow_cp:
        priors[OP_CP_LNS] = 0.35 * max(0, stagnation - 1)

    learned = {op: stats[op].ema_reward for op in valid}
    max_abs = max([abs(v) for v in learned.values()] + [1.0])
    score = {
        op: priors.get(op, 0.0) + 0.65 * learned.get(op, 0.0) / max_abs
        for op in valid
    }
    op = max(valid, key=lambda z: score[z])
    strength = 0.12 if stagnation == 0 else min(0.35, 0.14 + 0.05 * stagnation)
    mode = "intensification" if stagnation <= 1 else "diversification"
    return SearchDecision(operator=op, strength=strength, mode=mode, source="adaptive")


def _llm_decision(client: OllamaClient, context: dict[str, Any], allow_cp: bool) -> SearchDecision | None:
    valid = LOCAL_OPERATORS + ([OP_CP_LNS] if allow_cp else [])
    system_prompt = (
        "You are the high-level search controller for an FJSP-W solver. "
        "You never construct schedules directly. Choose exactly one validated low-level "
        "operator based on critical-path structure, machine/worker bottlenecks, population "
        "diversity, stagnation, and historical operator rewards. Return strict JSON only."
    )
    robust_hint = (
        "Note: When robust_ratio or robust_stdev is high, favor load-balancing relief operators "
        f"({OP_WORKER_RELIEF}, {OP_MACHINE_RELIEF}, {OP_COUPLED_RELIEF}) to reduce fragility.\n"
        if "robust_ratio" in context
        else ""
    )
    user_prompt = (
        "Objective: minimize makespan.\n"
        f"{robust_hint}"
        f"Allowed operators: {valid}\n"
        "Operator meanings:\n"
        f"- {OP_CRITICAL_SWAP}: reorder operations inside critical machine/worker blocks.\n"
        f"- {OP_CRITICAL_PAIR}: reassign a critical operation to a better feasible machine-worker pair.\n"
        f"- {OP_MACHINE_RELIEF}: move operations away from the bottleneck machine.\n"
        f"- {OP_WORKER_RELIEF}: move operations away from the bottleneck worker.\n"
        f"- {OP_COUPLED_RELIEF}: jointly relieve machine and worker bottlenecks.\n"
        f"- {OP_DESTROY_REPAIR}: perturb and reconstruct a critical/bottleneck subset.\n"
        f"- {OP_CP_LNS}: exact CP-SAT large-neighborhood intensification around critical/bottleneck operations.\n"
        "Return JSON with keys: operator, strength, mode, target.\n"
        "strength must be in [0.05, 0.40]. mode must be exploration, intensification, or diversification.\n"
        f"Search state:\n{json.dumps(context, separators=(',', ':'))}"
    )
    try:
        raw = client.generate_json(system_prompt, user_prompt)
        op = str(raw.get("operator", ""))
        if op not in valid:
            return None
        strength = float(raw.get("strength", 0.15))
        strength = float(np.clip(strength, 0.05, 0.40))
        mode = str(raw.get("mode", "intensification"))
        if mode not in {"exploration", "intensification", "diversification"}:
            mode = "intensification"
        target = str(raw.get("target", "critical"))
        return SearchDecision(op, strength, mode, target, "llm")
    except Exception:
        return None


# Memetic intensification
def _intensify_elites(pop: np.ndarray, fitness: np.ndarray, decision: SearchDecision, cfg: SolverConfig, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], n_machines: int, n_workers: int, rng: np.random.Generator, operator_stats: dict[str, OperatorStats], cp_seed: int, executor: ProcessPoolExecutor | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(fitness)
    n_refine = max(1, int(round(cfg.elite_local_search_frac * len(pop))))
    n_refine = min(n_refine, len(pop))
    total_gain = 0.0

    new_pop = pop.copy()
    new_fit = fitness.copy()

    # If CP-LNS was selected, apply it only to the best few individuals because it is much more expensive than semantic local moves.
    if decision.operator == OP_CP_LNS:
        selected = order[: max(1, min(3, n_refine))]
    else:
        selected = order[:n_refine]

    # Elite refinements are independent, so build one task per elite (each with its own seed) and run them on the worker pool when available.
    local_seeds = rng.integers(0, 2**31 - 1, size=len(selected))
    tasks = []
    for rank, idx in enumerate(selected):
        seed = cp_seed + rank if decision.operator == OP_CP_LNS else int(local_seeds[rank])
        tasks.append((decision.operator, new_pop[idx].copy(), cfg.neighborhood_candidates, seed, decision.strength, cfg.cp_lns_time_limit, cfg.cp_lns_min_destroy, cfg.cp_lns_destroy_frac))

    results = None
    if executor is not None and len(tasks) > 1:
        try:
            results = list(executor.map(_worker_refine, tasks))
        except Exception:
            results = None
    if results is None:
        ctx = dict(durations=durations, job_tokens=job_tokens, feasible_pairs=feasible_pairs, n_machines=n_machines, n_workers=n_workers)
        results = [_run_refine(t, ctx) for t in tasks]

    for idx, (y, fy, gain) in zip(selected, results):
        if fy < new_fit[idx] - 1e-12:
            new_pop[idx] = y
            new_fit[idx] = fy
        total_gain += float(gain)
        operator_stats[decision.operator].update(gain, cfg.reward_decay)

    return new_pop, new_fit, total_gain


# Main solver
def solve_instance(encoding: Any, n_iterations: int = 10, ea_generations_per_iteration: int = 20, pop_size: int = 80, use_llm: bool = True, ollama_model: str = "llama3.2", ollama_host: str = "http://localhost:11434", seed: int = 1, elite_frac: float = 0.10, immigrant_frac: float = 0.06, mutation_prob: float = 0.16, mutation_sigma: float = 0.055, local_search_trials: int = 8, use_cp_lns: bool = True, cp_lns_time_limit: float = 2.0, controller_mode: str = "llm", n_jobs: int | None = None, robust: bool = False, robust_n_simulations: int = 30, robust_uncertainty_factor: float = 2.0, robust_uncertainty_offset: float = 1.0, robust_uncertainty_source: str = "worker", robust_machine_breakdowns: bool = False, robust_worker_unavailabilities: bool = False, robust_risk_z: float = 1.0, robust_n_elites: int = 5) -> ScheduleResult:
    """
    Solve one FJSP-W instance.

    Parameters intentionally retain the most important arguments of the old solver so existing experiment scripts need only minimal changes.

    controller_mode:
        "llm"      : LLM chooses operators when available, adaptive fallback.
        "adaptive" : reward/context controller only; no LLM calls.
        "random"   : random valid operator each iteration (ablation baseline).

    n_jobs: worker processes for population evaluation and elite refinement (default: CPU count; 1 disables multiprocessing). LLM calls run in a background thread so the search never blocks on the server.

    robust: when True, at the end of every iteration the top ``robust_n_elites``
        individuals are scored by Monte-Carlo simulation (``src.llm_cpms.robustness``)
        against a fixed worker/machine uncertainty profile sampled once at the
        start of the run. The best risk-adjusted individual (minimizing
        ``mean + robust_risk_z * stdev``) is reinjected into the population
        (replacing the worst individual), and its robustness metrics
        (``robust_ratio``, ``robust_stdev``, ``robust_score``) are fed into the
        controller context for subsequent iterations. The final reported solution
        is this risk-adjusted incumbent instead of the nominal-makespan incumbent.
        Lower ``robust_uncertainty_factor`` means *more* severe uncertainty (see
        ``src.llm_cpms.robustness`` module docstring).
    """
    holders: list[Any] = []
    try:
        return _solve_core(encoding, n_iterations, ea_generations_per_iteration, pop_size, use_llm, ollama_model, ollama_host, seed, elite_frac, immigrant_frac, mutation_prob, mutation_sigma, local_search_trials, use_cp_lns, cp_lns_time_limit, controller_mode, n_jobs, holders, robust, robust_n_simulations, robust_uncertainty_factor, robust_uncertainty_offset, robust_uncertainty_source, robust_machine_breakdowns, robust_worker_unavailabilities, robust_risk_z, robust_n_elites)
    finally:
        for h in holders:
            h.shutdown(wait=False, cancel_futures=True)


def _solve_core(encoding: Any, n_iterations: int, ea_generations_per_iteration: int, pop_size: int, use_llm: bool, ollama_model: str, ollama_host: str, seed: int, elite_frac: float, immigrant_frac: float, mutation_prob: float, mutation_sigma: float, local_search_trials: int, use_cp_lns: bool, cp_lns_time_limit: float, controller_mode: str, n_jobs: int | None, holders: list[Any], robust: bool = False, robust_n_simulations: int = 30, robust_uncertainty_factor: float = 2.0, robust_uncertainty_offset: float = 1.0, robust_uncertainty_source: str = "worker", robust_machine_breakdowns: bool = False, robust_worker_unavailabilities: bool = False, robust_risk_z: float = 1.0, robust_n_elites: int = 5) -> ScheduleResult:
    durations = np.asarray(encoding.durations(), dtype=int)
    job_tokens = [int(j) for j in list(encoding.job_sequence())]
    n_ops = len(job_tokens)
    if n_ops == 0:
        raise ValueError("Empty encoding")

    n_machines = int(durations.shape[1])
    n_workers = int(durations.shape[2])
    feasible_pairs = _build_feasible_machine_worker_pairs(durations)
    if any(len(pairs) == 0 for pairs in feasible_pairs):
        raise ValueError("At least one operation has no feasible machine-worker pair")

    cfg = SolverConfig(n_iterations=int(max(1, n_iterations)), generations_per_iteration=int(max(1, ea_generations_per_iteration)), pop_size=int(max(8, pop_size)), use_llm=bool(use_llm), ollama_model=ollama_model, ollama_host=ollama_host, seed=int(seed), elite_frac=float(np.clip(elite_frac, 0.02, 0.35)), immigrant_frac=float(np.clip(immigrant_frac, 0.0, 0.30)), mutation_prob=float(np.clip(mutation_prob, 0.02, 0.70)), mutation_sigma=float(np.clip(mutation_sigma, 0.005, 0.25)), local_search_trials=int(max(1, local_search_trials)), use_cp_lns=bool(use_cp_lns), cp_lns_time_limit=float(max(0.05, cp_lns_time_limit)))

    robust_cfg: RobustConfig | None = None
    uncertainty_vector: list[list[float]] | None = None
    robust_best: np.ndarray | None = None
    robust_best_result = None
    if robust:
        robust_cfg = RobustConfig(n_simulations=max(2, int(robust_n_simulations)), uncertainty_factor=float(robust_uncertainty_factor), uncertainty_offset=float(robust_uncertainty_offset), uncertainty_source=robust_uncertainty_source, machine_breakdowns=bool(robust_machine_breakdowns), worker_unavailabilities=bool(robust_worker_unavailabilities), risk_z=float(robust_risk_z), n_elites=max(1, int(robust_n_elites)))
        # Sampled once: represents a fixed worker/machine reliability profile that
        # every candidate schedule this run is judged against.
        uncertainty_vector = build_uncertainty_vector(durations, robust_cfg, seed=cfg.seed)

    rng = np.random.default_rng(cfg.seed)
    n_procs = int(n_jobs) if n_jobs is not None else (os.cpu_count() or 1)
    executor = _make_pool(n_procs, durations, job_tokens, feasible_pairs, n_machines, n_workers)
    if executor is not None:
        holders.append(executor)
    n_chunks = n_procs if executor is not None else 1
    llm_thread = ThreadPoolExecutor(max_workers=1)
    holders.append(llm_thread)
    llm_future: Future | None = None

    pop = _make_initial_population(cfg.pop_size, durations, job_tokens, feasible_pairs, rng)
    fitness = _evaluate_population(pop, durations, job_tokens, feasible_pairs, executor, n_chunks)

    operator_stats = {name: OperatorStats() for name in ALL_OPERATORS}

    client = OllamaClient(OllamaConfig(model=cfg.ollama_model, host=cfg.ollama_host, temperature=cfg.ollama_temperature, timeout=cfg.ollama_timeout))
    llm_available = bool(controller_mode.lower() == "llm" and cfg.use_llm and client.is_reachable())

    global_best_idx = int(np.argmin(fitness))
    global_best = pop[global_best_idx].copy()
    global_best_fit = float(fitness[global_best_idx])
    prev_iteration_best = global_best_fit
    stagnation = 0
    logs: list[dict[str, Any]] = []

    for iteration in range(cfg.n_iterations):
        iter_t0 = time.perf_counter()

        # Evolutionary exploration stage
        for _gen in range(cfg.generations_per_iteration):
            order = np.argsort(fitness)
            elite_count = max(1, int(round(cfg.elite_frac * cfg.pop_size)))
            immigrant_count = int(round(cfg.immigrant_frac * cfg.pop_size))
            # Preallocated next generation, written in place.
            next_pop = np.empty_like(pop)
            next_pop[:elite_count] = pop[order[:elite_count]]
            filled = elite_count
            n_regular = max(filled, cfg.pop_size - immigrant_count)
            while filled < cfg.pop_size:
                if filled >= n_regular:
                    row = next_pop[filled]
                    if rng.random() < 0.5:
                        row[:] = rng.random(2 * n_ops)
                    else:
                        row[:n_ops] = rng.random(n_ops)
                        strategy = ["fastest", "machine_balance", "worker_balance", "coupled"][int(rng.integers(0, 4))]
                        row[n_ops:] = _heuristic_assignment_keys(durations, feasible_pairs, rng, strategy)
                    filled += 1
                    continue

                a = _tournament_pick(fitness, cfg.tournament_k, rng)
                b = _tournament_pick(fitness, cfg.tournament_k, rng)
                child = _uniform_segment_crossover(pop[a], pop[b], n_ops, cfg.crossover_prob, rng, out=next_pop[filled])

                # Cooperative subproblem focus: sequence vs resource assignment.
                r = rng.random()
                focus = "priority" if r < 0.33 else "assignment" if r < 0.66 else "both"
                _gaussian_mutation(child, n_ops, cfg.mutation_prob, cfg.mutation_sigma, rng, focus=focus, inplace=True)
                filled += 1

            pop = next_pop
            fitness = _evaluate_population(pop, durations, job_tokens, feasible_pairs, executor, n_chunks)

            best_idx = int(np.argmin(fitness))
            if float(fitness[best_idx]) < global_best_fit - 1e-12:
                global_best_fit = float(fitness[best_idx])
                global_best = pop[best_idx].copy()

        # Build the controller's state representation
        best_idx = int(np.argmin(fitness))
        best_sched = _decode_schedule(pop[best_idx], durations, job_tokens, feasible_pairs)
        if best_sched is None:
            # Should be rare because decoder errors receive huge penalty.
            best_sched = _decode_schedule(global_best, durations, job_tokens, feasible_pairs)
        if best_sched is None:
            raise RuntimeError("Could not decode any feasible incumbent")

        graph = _build_critical_graph(best_sched, job_tokens, n_machines, n_workers)
        context = _context_dict(best_sched, graph, pop, fitness, feasible_pairs, operator_stats, stagnation, robust_best_result)

        allow_cp = bool(cfg.use_cp_lns and HAS_ORTOOLS)
        mode = controller_mode.lower().strip()

        if mode == "random":
            valid = LOCAL_OPERATORS + ([OP_CP_LNS] if allow_cp else [])
            decision = SearchDecision(operator=valid[int(rng.integers(0, len(valid)))], strength=float(rng.uniform(0.08, 0.28)), mode="exploration", source="random")
        else:
            decision = None
            # Consume a finished background LLM answer, if any.
            if llm_future is not None and llm_future.done():
                try:
                    decision = llm_future.result()
                except Exception:
                    decision = None
                llm_future = None
            # Submit a new request when due; the GA keeps running meanwhile.
            if llm_available and llm_future is None and iteration % max(1, cfg.llm_every_iterations) == 0:
                llm_future = llm_thread.submit(_llm_decision, client, dict(context), allow_cp)
            if decision is None:
                decision = _adaptive_decision(context, operator_stats, rng, cfg.controller_exploration, allow_cp)

        # Strong deterministic safety rule: after sustained stagnation, CP-LNS
        # gets an opportunity even if the controller selected another operator.
        if (
            allow_cp
            and stagnation >= cfg.cp_lns_stagnation_trigger
            and decision.operator != OP_CP_LNS
            and iteration % 2 == 1
        ):
            decision = SearchDecision(OP_CP_LNS, strength=max(cfg.cp_lns_destroy_frac, decision.strength), mode="intensification", target="critical+bottleneck", source=f"{decision.source}+stagnation_override")

        # Memetic intensification stage
        pop, fitness, ls_gain = _intensify_elites(pop, fitness, decision, cfg, durations, job_tokens, feasible_pairs, n_machines, n_workers, rng, operator_stats, cp_seed=cfg.seed + 1000 * (iteration + 1), executor=executor)

        best_idx = int(np.argmin(fitness))
        iter_best = float(fitness[best_idx])
        if iter_best < global_best_fit - 1e-12:
            global_best_fit = iter_best
            global_best = pop[best_idx].copy()

        # Adapt generic evolutionary pressure to stagnation.
        if global_best_fit < prev_iteration_best - 1e-12:
            stagnation = 0
            cfg.mutation_prob = max(0.04, cfg.mutation_prob * 0.96)
            cfg.mutation_sigma = max(0.01, cfg.mutation_sigma * 0.96)
            cfg.immigrant_frac = max(0.02, cfg.immigrant_frac * 0.95)
        else:
            stagnation += 1
            if stagnation >= cfg.stagnation_patience:
                cfg.mutation_prob = min(0.55, cfg.mutation_prob * 1.12)
                cfg.mutation_sigma = min(0.18, cfg.mutation_sigma * 1.10)
                cfg.immigrant_frac = min(0.22, cfg.immigrant_frac + 0.015)

        prev_iteration_best = min(prev_iteration_best, global_best_fit)

        robust_entry: dict[str, Any] = {}
        if robust_cfg is not None:
            elite_order = np.argsort(fitness)[: robust_cfg.n_elites]
            for rank, idx in enumerate(elite_order):
                cand_sched = _decode_schedule(pop[idx], durations, job_tokens, feasible_pairs)
                if cand_sched is None:
                    continue
                rr = robust_score(cand_sched, job_tokens, durations, uncertainty_vector, robust_cfg, seed=cfg.seed + 7919 * (iteration + 1) + rank)
                if robust_best_result is None or rr.score < robust_best_result.score - 1e-9:
                    robust_best = pop[idx].copy()
                    robust_best_result = rr
            if robust_best_result is not None:
                robust_entry = {
                    "robust_score": robust_best_result.score,
                    "robust_mean": robust_best_result.mean,
                    "robust_stdev": robust_best_result.stdev,
                    "robust_ratio": robust_best_result.ratio,
                }
                # Closed-loop feedback: preserve robust_best in the population for next iteration
                if robust_best is not None:
                    worst_idx = int(np.argmax(fitness))
                    pop[worst_idx] = robust_best.copy()
                    fitness[worst_idx] = float(_evaluate_batch(robust_best[None, :], durations, job_tokens, feasible_pairs)[0])

        logs.append({"iteration": iteration, "best": global_best_fit, "population_best": iter_best, "population_mean": float(np.mean(fitness)), "population_std": float(np.std(fitness)), "diversity": _population_diversity(pop), "stagnation": stagnation, "operator": decision.operator, "controller_source": decision.source, "controller_mode": decision.mode, "strength": decision.strength, "local_search_gain": float(ls_gain), "critical_ops": len(graph.critical_ops), "bottleneck_machine": graph.bottleneck_machine, "bottleneck_worker": graph.bottleneck_worker, "machine_load_cv": _cv(graph.machine_load), "worker_load_cv": _cv(graph.worker_load), "mutation_prob": cfg.mutation_prob, "mutation_sigma": cfg.mutation_sigma, "immigrant_frac": cfg.immigrant_frac, "elapsed_s": float(time.perf_counter() - iter_t0), **robust_entry})

    # When robustness-aware tracking is enabled, report whichever evaluated
    # individual minimized the risk-adjusted simulated makespan instead of the
    # nominal-makespan incumbent.
    chosen_vector = robust_best if (robust_cfg is not None and robust_best is not None) else global_best
    final = _decode_schedule(chosen_vector, durations, job_tokens, feasible_pairs)
    if final is None:
        raise RuntimeError("Revised LLM-CPMS failed to produce a feasible solution")

    result = ScheduleResult(makespan=float(final.fitness), sequence=final.sequence, machines=final.machines, workers=final.workers, start_times=final.start_times, logs=logs)
    if robust_best_result is not None:
        result.robust_mean = robust_best_result.mean
        result.robust_stdev = robust_best_result.stdev
        result.robust_ratio = robust_best_result.ratio
    return result


# Convenience aliases for experiments / ablations
def solve_llm_cpms(encoding: Any, **kwargs: Any) -> ScheduleResult:
    """Full proposed method: LLM controller + semantic memetic search + CP-LNS."""
    kwargs.setdefault("controller_mode", "llm")
    kwargs.setdefault("use_llm", True)
    kwargs.setdefault("use_cp_lns", True)
    return solve_instance(encoding, **kwargs)


def solve_adaptive_no_llm(encoding: Any, **kwargs: Any) -> ScheduleResult:
    """Ablation: same search engine but reward-based controller instead of LLM."""
    kwargs.setdefault("controller_mode", "adaptive")
    kwargs.setdefault("use_llm", False)
    return solve_instance(encoding, **kwargs)


def solve_random_controller(encoding: Any, **kwargs: Any) -> ScheduleResult:
    """Ablation: same search engine with random operator selection."""
    kwargs.setdefault("controller_mode", "random")
    kwargs.setdefault("use_llm", False)
    return solve_instance(encoding, **kwargs)
