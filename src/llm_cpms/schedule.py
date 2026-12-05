"""Schedule representation: decoding, evaluation, and critical-path analysis.

Candidates are random-key vectors ``[priority | machine_worker_selector]``, decoded through ``src.pymoo_solver`` and scored via ``util.evaluation``. 
This module has no dependency on the search/controller layers above it.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.pymoo_solver import _decode_candidate
from util import evaluation


@dataclass
class ScheduleResult:
    makespan: float
    sequence: list[int]
    machines: list[int]
    workers: list[int]
    start_times: list[int]
    logs: list[dict[str, Any]] = field(default_factory=list)
    robust_mean: float | None = None
    robust_stdev: float | None = None
    robust_ratio: float | None = None


@dataclass
class DecodedSchedule:
    vector: np.ndarray
    fitness: float
    sequence: list[int]
    machines: list[int]
    workers: list[int]
    start_times: list[int]
    durations: np.ndarray
    end_times: np.ndarray


@dataclass
class CriticalGraph:
    successors: dict[int, list[int]]
    predecessors: dict[int, list[int]]
    critical_ops: list[int]
    critical_edges: list[tuple[int, int]]
    slack: np.ndarray
    earliest_start: np.ndarray
    latest_start: np.ndarray
    topo_order: list[int]
    machine_blocks: list[list[int]]
    worker_blocks: list[list[int]]
    bottleneck_machine: int | None
    bottleneck_worker: int | None
    machine_load: np.ndarray
    worker_load: np.ndarray


# Core decoding / fitness
def _evaluate_candidate(x: np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]]) -> float:
    try:
        sequence, machines, workers = _decode_candidate(x, job_tokens, feasible_pairs)
        start_times, machines, workers = evaluation.translate(sequence, machines, workers, durations)
        return float(evaluation.makespan(start_times, machines, workers, durations))
    except Exception:
        return 1e12


def _decode_schedule(x: np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]]) -> DecodedSchedule | None:
    try:
        sequence, machines, workers = _decode_candidate(x, job_tokens, feasible_pairs)
        start_times, machines, workers = evaluation.translate(sequence, machines, workers, durations)
        fit = float(evaluation.makespan(start_times, machines, workers, durations))
        proc = np.array([durations[i, int(machines[i]), int(workers[i])] for i in range(len(job_tokens))], dtype=float)
        st = np.asarray(start_times, dtype=float)
        return DecodedSchedule(vector=np.asarray(x, dtype=float).copy(), fitness=fit, sequence=[int(v) for v in sequence], machines=[int(v) for v in machines], workers=[int(v) for v in workers], start_times=[int(v) for v in start_times], durations=proc, end_times=st + proc)
    except Exception:
        return None


def _evaluate_batch(X: np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]]) -> np.ndarray:
    """Evaluate a 2D batch of candidates (rows) and return their makespans.

    Decoding (priority argsort, machine/worker lookup) and the makespan reduction are vectorized over the whole batch. 
    The schedule builder ``evaluation.translate`` is inherently sequential and data dependent, so it still runs once per row.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    batch = X.shape[0]
    n_ops = len(job_tokens)
    tokens = np.asarray(job_tokens, dtype=int)

    max_opts = max(len(p) for p in feasible_pairs)
    opt_m = np.zeros((n_ops, max_opts), dtype=int)
    opt_w = np.zeros((n_ops, max_opts), dtype=int)
    n_opts = np.empty(n_ops, dtype=int)
    for op, pairs in enumerate(feasible_pairs):
        n_opts[op] = len(pairs)
        for k, (m, w) in enumerate(pairs):
            opt_m[op, k] = m
            opt_w[op, k] = w

    sequences = tokens[np.argsort(X[:, :n_ops], axis=1)]
    sel = np.clip(X[:, n_ops:], 0.0, 1.0)
    idx = np.minimum((sel * n_opts).astype(int), n_opts - 1)
    rows = np.arange(n_ops)
    machines = opt_m[rows, idx]
    workers = opt_w[rows, idx]

    fit = np.full(batch, 1e12, dtype=float)
    starts = np.zeros((batch, n_ops), dtype=float)
    valid = np.zeros(batch, dtype=bool)
    for b in range(batch):
        try:
            st, _, _ = evaluation.translate([int(v) for v in sequences[b]], machines[b].tolist(), workers[b].tolist(), durations)
            if len(st) == n_ops:
                starts[b] = st
                valid[b] = True
        except Exception:
            pass
    if valid.any():
        proc = durations[rows[None, :], machines, workers]
        fit[valid] = (starts + proc).max(axis=1)[valid]
    return fit


# Representation helpers
def _assignment_key_for_pair(op: int, pair: tuple[int, int], feasible_pairs: list[list[tuple[int, int]]]) -> float:
    """
    Encode a desired feasible-pair index as a random-key value.

    This assumes the imported decoder uses the standard mapping floor(key * len(feasible_pairs[op])) with clipping. 
    This is the same convention commonly used by the existing random-key solver. 
    If your decoder uses a different mapping, only this helper needs to be adjusted.
    """
    pairs = feasible_pairs[op]
    if not pairs:
        return 0.5
    try:
        idx = pairs.index((int(pair[0]), int(pair[1])))
    except ValueError:
        idx = 0
    return float((idx + 0.5) / len(pairs))


def _set_pair_gene(x: np.ndarray, op: int, pair: tuple[int, int], n_ops: int, feasible_pairs: list[list[tuple[int, int]]]) -> None:
    x[n_ops + op] = _assignment_key_for_pair(op, pair, feasible_pairs)


def _pair_processing_time(durations: np.ndarray, op: int, pair: tuple[int, int]) -> float:
    return float(durations[op, int(pair[0]), int(pair[1])])


# Problem-aware initialization
def _heuristic_assignment_keys(durations: np.ndarray, feasible_pairs: list[list[tuple[int, int]]], rng: np.random.Generator, strategy: str) -> np.ndarray:
    n_ops = len(feasible_pairs)
    n_machines = durations.shape[1]
    n_workers = durations.shape[2]
    machine_load = np.zeros(n_machines, dtype=float)
    worker_load = np.zeros(n_workers, dtype=float)
    keys = np.zeros(n_ops, dtype=float)

    for op in range(n_ops):
        pairs = feasible_pairs[op]
        if not pairs:
            keys[op] = rng.random()
            continue

        scored: list[tuple[float, tuple[int, int]]] = []
        pvals = [_pair_processing_time(durations, op, p) for p in pairs]
        pmax = max(max(pvals), 1.0)
        mden = max(float(machine_load.max()), 1.0)
        wden = max(float(worker_load.max()), 1.0)

        for pair, p in zip(pairs, pvals):
            m, w = pair
            if strategy == "fastest":
                score = p
            elif strategy == "machine_balance":
                score = 0.35 * (p / pmax) + 0.65 * (machine_load[m] / mden)
            elif strategy == "worker_balance":
                score = 0.35 * (p / pmax) + 0.65 * (worker_load[w] / wden)
            else:  # coupled
                score = (
                    0.45 * (p / pmax)
                    + 0.275 * (machine_load[m] / mden)
                    + 0.275 * (worker_load[w] / wden)
                )
            scored.append((float(score), pair))

        scored.sort(key=lambda z: z[0])
        # Small randomized restricted candidate list to preserve diversity.
        rcl = scored[: max(1, min(3, len(scored)))]
        _, chosen = rcl[int(rng.integers(0, len(rcl)))]
        p = _pair_processing_time(durations, op, chosen)
        machine_load[chosen[0]] += p
        worker_load[chosen[1]] += p
        keys[op] = _assignment_key_for_pair(op, chosen, feasible_pairs)

    return keys


def _make_initial_population(pop_size: int, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], rng: np.random.Generator) -> np.ndarray:
    n_ops = len(job_tokens)
    pop = np.zeros((pop_size, 2 * n_ops), dtype=float)
    strategies = ["fastest", "machine_balance", "worker_balance", "coupled"]

    # About 30% fully random, 70% problem-aware.
    n_random = max(1, int(round(0.30 * pop_size)))
    pop[:n_random] = rng.random((n_random, 2 * n_ops))

    for i in range(n_random, pop_size):
        strategy = strategies[(i - n_random) % len(strategies)]
        # Priority keys remain diverse random keys; assignment is informed.
        pop[i, :n_ops] = rng.random(n_ops)
        pop[i, n_ops:] = _heuristic_assignment_keys(durations, feasible_pairs, rng, strategy)

        # Mild perturbation keeps heuristically generated individuals distinct.
        pop[i] = np.clip(pop[i] + rng.normal(0.0, 0.01, size=2 * n_ops), 0.0, 1.0)

    return pop


# Schedule graph / critical-path analysis
def _job_operation_lists(job_tokens: list[int]) -> dict[int, list[int]]:
    jobs: dict[int, list[int]] = defaultdict(list)
    for op, job in enumerate(job_tokens):
        jobs[int(job)].append(op)
    return dict(jobs)


def _add_arc(u: int, v: int, successors: dict[int, list[int]], predecessors: dict[int, list[int]]) -> None:
    if u == v:
        return
    if v not in successors[u]:
        successors[u].append(v)
    if u not in predecessors[v]:
        predecessors[v].append(u)


def _resource_sequences(values: list[int], start: np.ndarray, end: np.ndarray) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for op, r in enumerate(values):
        groups[int(r)].append(op)
    for r, ops in groups.items():
        ops.sort(key=lambda i: (float(start[i]), float(end[i]), i))
    return dict(groups)


def _topological_order(n_ops: int, successors: dict[int, list[int]], predecessors: dict[int, list[int]]) -> list[int]:
    indeg = [len(predecessors[i]) for i in range(n_ops)]
    q = deque(i for i in range(n_ops) if indeg[i] == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in successors[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order


def _critical_blocks_for_resource(resource_sequences: dict[int, list[int]], critical_set: set[int]) -> list[list[int]]:
    blocks: list[list[int]] = []
    for ops in resource_sequences.values():
        cur: list[int] = []
        for op in ops:
            if op in critical_set:
                cur.append(op)
            else:
                if len(cur) >= 2:
                    blocks.append(cur)
                cur = []
        if len(cur) >= 2:
            blocks.append(cur)
    return blocks


def _build_critical_graph(sched: DecodedSchedule, job_tokens: list[int], n_machines: int, n_workers: int) -> CriticalGraph:
    n_ops = len(job_tokens)
    start = np.asarray(sched.start_times, dtype=float)
    end = sched.end_times
    p = sched.durations

    successors: dict[int, list[int]] = {i: [] for i in range(n_ops)}
    predecessors: dict[int, list[int]] = {i: [] for i in range(n_ops)}

    # Job precedence arcs.
    for ops in _job_operation_lists(job_tokens).values():
        for a, b in zip(ops[:-1], ops[1:]):
            _add_arc(a, b, successors, predecessors)

    # Machine / worker disjunctive arcs induced by the incumbent schedule.
    machine_seq = _resource_sequences(sched.machines, start, end)
    worker_seq = _resource_sequences(sched.workers, start, end)

    for ops in machine_seq.values():
        for a, b in zip(ops[:-1], ops[1:]):
            _add_arc(a, b, successors, predecessors)

    for ops in worker_seq.values():
        for a, b in zip(ops[:-1], ops[1:]):
            _add_arc(a, b, successors, predecessors)

    topo = _topological_order(n_ops, successors, predecessors)

    # The graph should be acyclic for a feasible schedule. 
    # If a rare tie-induced cycle appears, fall back to actual start-time order for robust diagnostics.
    if len(topo) != n_ops:
        topo = sorted(range(n_ops), key=lambda i: (start[i], end[i], i))
        successors = {i: [] for i in range(n_ops)}
        predecessors = {i: [] for i in range(n_ops)}
        for ops in _job_operation_lists(job_tokens).values():
            for a, b in zip(ops[:-1], ops[1:]):
                if start[a] <= start[b] + 1e-9:
                    _add_arc(a, b, successors, predecessors)
        for groups in (machine_seq, worker_seq):
            for ops in groups.values():
                for a, b in zip(ops[:-1], ops[1:]):
                    _add_arc(a, b, successors, predecessors)

    # Longest paths from source to operation starts.
    es = np.zeros(n_ops, dtype=float)
    for u in topo:
        if predecessors[u]:
            es[u] = max(es[v] + p[v] for v in predecessors[u])

    cmax_graph = max(float(es[i] + p[i]) for i in range(n_ops)) if n_ops else 0.0
    cmax = max(cmax_graph, float(sched.fitness))

    # Latest starts from sink backwards.
    ls = np.full(n_ops, cmax, dtype=float)
    for u in reversed(topo):
        if successors[u]:
            ls[u] = min(ls[v] - p[u] for v in successors[u])
        else:
            ls[u] = cmax - p[u]

    slack = np.maximum(0.0, ls - es)
    tol = 1e-7
    critical = [i for i in range(n_ops) if slack[i] <= tol]
    critical_set = set(critical)
    critical_edges = [
        (u, v)
        for u in range(n_ops)
        for v in successors[u]
        if u in critical_set and v in critical_set and abs((es[u] + p[u]) - es[v]) <= 1e-6
    ]

    machine_load = np.zeros(n_machines, dtype=float)
    worker_load = np.zeros(n_workers, dtype=float)
    for op in range(n_ops):
        machine_load[sched.machines[op]] += p[op]
        worker_load[sched.workers[op]] += p[op]

    bm = int(np.argmax(machine_load)) if n_machines > 0 else None
    bw = int(np.argmax(worker_load)) if n_workers > 0 else None

    return CriticalGraph(successors=successors, predecessors=predecessors, critical_ops=critical, critical_edges=critical_edges, slack=slack, earliest_start=es, latest_start=ls, topo_order=topo, machine_blocks=_critical_blocks_for_resource(machine_seq, critical_set), worker_blocks=_critical_blocks_for_resource(worker_seq, critical_set), bottleneck_machine=bm, bottleneck_worker=bw, machine_load=machine_load, worker_load=worker_load)


# Population / search diagnostics
def _population_diversity(pop: np.ndarray) -> float:
    if len(pop) <= 1:
        return 0.0
    return float(np.mean(np.std(pop, axis=0)))


def _cv(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.std(x) / (np.mean(x) + 1e-9))


def _criticality_scores(sched: DecodedSchedule, graph: CriticalGraph, feasible_pairs: list[list[tuple[int, int]]]) -> np.ndarray:
    n_ops = len(sched.sequence)
    if n_ops == 0:
        return np.zeros(0)
    max_p = max(float(np.max(sched.durations)), 1.0)
    max_ml = max(float(np.max(graph.machine_load)), 1.0)
    max_wl = max(float(np.max(graph.worker_load)), 1.0)
    scores = np.zeros(n_ops, dtype=float)
    for i in range(n_ops):
        m = sched.machines[i]
        w = sched.workers[i]
        flex_penalty = 1.0 / max(1, len(feasible_pairs[i]))
        slack_term = 1.0 / (1.0 + float(graph.slack[i]))
        scores[i] = (
            0.30 * (sched.durations[i] / max_p)
            + 0.22 * (graph.machine_load[m] / max_ml)
            + 0.22 * (graph.worker_load[w] / max_wl)
            + 0.18 * slack_term
            + 0.08 * flex_penalty
        )
    return scores
