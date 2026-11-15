"""Genetic operators, semantic FJSP-W neighborhoods, and CP-SAT LNS.

These are the low-level search moves selected by the controller in
``src.llm_cmcp.solver``; this module only depends on the schedule
representation layer (``src.llm_cmcp.schedule``), never on the controller.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from src.llm_cmcp.schedule import (
    CriticalGraph,
    DecodedSchedule,
    _build_critical_graph,
    _criticality_scores,
    _decode_schedule,
    _evaluate_batch,
    _evaluate_candidate,
    _job_operation_lists,
    _pair_processing_time,
    _set_pair_gene,
)

try:
    from ortools.sat.python import cp_model
    HAS_ORTOOLS = True
except Exception:  # pragma: no cover - optional dependency
    cp_model = None
    HAS_ORTOOLS = False


# Genetic operators


def _tournament_pick(fitness: np.ndarray, k: int, rng: np.random.Generator) -> int:
    k_eff = min(max(2, int(k)), len(fitness))
    idx = rng.choice(len(fitness), size=k_eff, replace=False)
    return int(idx[np.argmin(fitness[idx])])


def _uniform_segment_crossover(a: np.ndarray, b: np.ndarray, n_ops: int, probability: float, rng: np.random.Generator, out: np.ndarray | None = None) -> np.ndarray:
    child = out if out is not None else np.empty_like(a)
    child[:] = a
    if rng.random() >= probability:
        return child

    # Treat priority and assignment chromosomes as separate subproblems.
    for lo, hi in ((0, n_ops), (n_ops, 2 * n_ops)):
        mask = rng.random(hi - lo) < 0.5
        seg = child[lo:hi]
        seg[mask] = b[lo:hi][mask]
    np.clip(child, 0.0, 1.0, out=child)
    return child


def _gaussian_mutation(x: np.ndarray, n_ops: int, probability: float, sigma: float, rng: np.random.Generator, focus: str = "both", inplace: bool = False) -> np.ndarray:
    y = x if inplace else x.copy()
    if focus == "priority":
        lo, hi = 0, n_ops
    elif focus == "assignment":
        lo, hi = n_ops, 2 * n_ops
    else:
        lo, hi = 0, 2 * n_ops

    mask = rng.random(hi - lo) < probability
    chosen = np.flatnonzero(mask) + lo
    if chosen.size:
        y[chosen] += rng.normal(0.0, sigma, size=len(chosen))
    np.clip(y, 0.0, 1.0, out=y)
    return y


# Semantic FJSP-W neighborhoods


OP_CRITICAL_SWAP = "critical_priority_swap"
OP_CRITICAL_PAIR = "critical_pair_reassign"
OP_MACHINE_RELIEF = "bottleneck_machine_relief"
OP_WORKER_RELIEF = "bottleneck_worker_relief"
OP_COUPLED_RELIEF = "coupled_resource_relief"
OP_DESTROY_REPAIR = "critical_destroy_repair"
OP_CP_LNS = "cp_lns"

LOCAL_OPERATORS = [
    OP_CRITICAL_SWAP,
    OP_CRITICAL_PAIR,
    OP_MACHINE_RELIEF,
    OP_WORKER_RELIEF,
    OP_COUPLED_RELIEF,
    OP_DESTROY_REPAIR,
]
ALL_OPERATORS = LOCAL_OPERATORS + [OP_CP_LNS]


def _best_of_candidates(incumbent: np.ndarray, candidates: list[np.ndarray] | np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]]) -> tuple[np.ndarray, float]:
    batch = np.empty((len(candidates) + 1, len(incumbent)), dtype=float)
    batch[0] = incumbent
    for i, cand in enumerate(candidates):
        batch[i + 1] = cand
    fits = _evaluate_batch(batch, durations, job_tokens, feasible_pairs)
    base_fit = float(fits[0])
    if len(candidates) == 0:
        return incumbent.copy(), base_fit
    k = int(np.argmin(fits[1:])) + 1
    if fits[k] < base_fit - 1e-12:
        return batch[k].copy(), float(fits[k])
    return incumbent.copy(), base_fit


def _critical_priority_swap_candidates(x: np.ndarray, sched: DecodedSchedule, graph: CriticalGraph, n_candidates: int, rng: np.random.Generator) -> list[np.ndarray]:
    candidates: list[np.ndarray] = []
    blocks = graph.machine_blocks + graph.worker_blocks
    if not blocks:
        crit = graph.critical_ops
        if len(crit) >= 2:
            blocks = [crit]

    for _ in range(n_candidates):
        if not blocks:
            break
        block = blocks[int(rng.integers(0, len(blocks)))]
        if len(block) < 2:
            continue
        a_idx = int(rng.integers(0, len(block) - 1))
        a, b = block[a_idx], block[a_idx + 1]
        cand = x.copy()
        cand[a], cand[b] = cand[b], cand[a]
        candidates.append(cand)

        # Insertion-like move: pull one operation's priority just across another.
        cand2 = x.copy()
        eps = 1e-4 * (1.0 + rng.random())
        if rng.random() < 0.5:
            cand2[a] = np.clip(cand2[b] - eps, 0.0, 1.0)
        else:
            cand2[b] = np.clip(cand2[a] - eps, 0.0, 1.0)
        candidates.append(cand2)
    return candidates


def _rank_alternative_pairs(op: int, sched: DecodedSchedule, graph: CriticalGraph, durations: np.ndarray, feasible_pairs: list[list[tuple[int, int]]], mode: str) -> list[tuple[int, int]]:
    cur = (sched.machines[op], sched.workers[op])
    pairs = feasible_pairs[op]
    if len(pairs) <= 1:
        return []

    pvals = np.array([_pair_processing_time(durations, op, p) for p in pairs], dtype=float)
    pden = max(float(pvals.max()), 1.0)
    mden = max(float(graph.machine_load.max()), 1.0)
    wden = max(float(graph.worker_load.max()), 1.0)

    scored: list[tuple[float, tuple[int, int]]] = []
    for pair, p in zip(pairs, pvals):
        if pair == cur:
            continue
        m, w = pair
        if mode == "machine":
            score = 0.35 * p / pden + 0.55 * graph.machine_load[m] / mden + 0.10 * graph.worker_load[w] / wden
        elif mode == "worker":
            score = 0.35 * p / pden + 0.10 * graph.machine_load[m] / mden + 0.55 * graph.worker_load[w] / wden
        elif mode == "coupled":
            score = 0.40 * p / pden + 0.30 * graph.machine_load[m] / mden + 0.30 * graph.worker_load[w] / wden
        else:  # critical pair
            score = 0.60 * p / pden + 0.20 * graph.machine_load[m] / mden + 0.20 * graph.worker_load[w] / wden
        scored.append((float(score), pair))
    scored.sort(key=lambda z: z[0])
    return [p for _, p in scored]


def _pair_reassignment_candidates(x: np.ndarray, sched: DecodedSchedule, graph: CriticalGraph, durations: np.ndarray, feasible_pairs: list[list[tuple[int, int]]], n_candidates: int, mode: str, rng: np.random.Generator) -> list[np.ndarray]:
    n_ops = len(sched.sequence)
    scores = _criticality_scores(sched, graph, feasible_pairs)

    if mode == "machine":
        pool = [i for i in graph.critical_ops if sched.machines[i] == graph.bottleneck_machine]
        if not pool:
            pool = [i for i in range(n_ops) if sched.machines[i] == graph.bottleneck_machine]
    elif mode == "worker":
        pool = [i for i in graph.critical_ops if sched.workers[i] == graph.bottleneck_worker]
        if not pool:
            pool = [i for i in range(n_ops) if sched.workers[i] == graph.bottleneck_worker]
    elif mode == "coupled":
        pool = [
            i for i in graph.critical_ops
            if sched.machines[i] == graph.bottleneck_machine or sched.workers[i] == graph.bottleneck_worker
        ]
    else:
        pool = list(graph.critical_ops)

    if not pool:
        pool = list(range(n_ops))
    pool.sort(key=lambda i: scores[i], reverse=True)
    pool = pool[: max(4, min(len(pool), 16))]

    candidates: list[np.ndarray] = []
    for op in pool:
        alternatives = _rank_alternative_pairs(op, sched, graph, durations, feasible_pairs, mode)
        for pair in alternatives[:3]:
            cand = x.copy()
            _set_pair_gene(cand, op, pair, n_ops, feasible_pairs)
            candidates.append(cand)
            if len(candidates) >= n_candidates:
                return candidates

    rng.shuffle(candidates)
    return candidates[:n_candidates]


def _destroy_repair_candidates(x: np.ndarray, sched: DecodedSchedule, graph: CriticalGraph, durations: np.ndarray, feasible_pairs: list[list[tuple[int, int]]], n_candidates: int, strength: float, rng: np.random.Generator) -> list[np.ndarray]:
    n_ops = len(sched.sequence)
    scores = _criticality_scores(sched, graph, feasible_pairs)
    ranking = list(np.argsort(scores)[::-1])
    k = max(2, int(round(np.clip(strength, 0.05, 0.50) * n_ops)))
    target = ranking[: min(k, n_ops)]

    # One preallocated block; each candidate is a row view mutated in place.
    block = np.tile(np.asarray(x, dtype=float), (n_candidates, 1))
    candidates: list[np.ndarray] = []
    for r in range(n_candidates):
        cand = block[r]
        chosen = target.copy()
        rng.shuffle(chosen)
        chosen = chosen[: max(2, int(0.7 * len(chosen)))]

        # Reshuffle priority signals for target ops.
        vals = cand[chosen].copy()
        rng.shuffle(vals)
        cand[chosen] = np.clip(vals + rng.normal(0.0, 0.02, len(chosen)), 0.0, 1.0)

        # Greedily bias resource assignments to balanced alternatives.
        for op in chosen:
            alt = _rank_alternative_pairs(op, sched, graph, durations, feasible_pairs, "coupled")
            if alt:
                rcl = alt[: min(3, len(alt))]
                pair = rcl[int(rng.integers(0, len(rcl)))]
                _set_pair_gene(cand, op, pair, n_ops, feasible_pairs)
        candidates.append(cand)
    return candidates


def _apply_local_operator(operator: str, x: np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], n_machines: int, n_workers: int, rng: np.random.Generator, n_candidates: int, strength: float) -> tuple[np.ndarray, float, float]:
    sched = _decode_schedule(x, durations, job_tokens, feasible_pairs)
    if sched is None:
        f = _evaluate_candidate(x, durations, job_tokens, feasible_pairs)
        return x.copy(), f, 0.0

    graph = _build_critical_graph(sched, job_tokens, n_machines, n_workers)

    if operator == OP_CRITICAL_SWAP:
        cands = _critical_priority_swap_candidates(x, sched, graph, n_candidates, rng)
    elif operator == OP_CRITICAL_PAIR:
        cands = _pair_reassignment_candidates(x, sched, graph, durations, feasible_pairs, n_candidates, "critical", rng)
    elif operator == OP_MACHINE_RELIEF:
        cands = _pair_reassignment_candidates(x, sched, graph, durations, feasible_pairs, n_candidates, "machine", rng)
    elif operator == OP_WORKER_RELIEF:
        cands = _pair_reassignment_candidates(x, sched, graph, durations, feasible_pairs, n_candidates, "worker", rng)
    elif operator == OP_COUPLED_RELIEF:
        cands = _pair_reassignment_candidates(x, sched, graph, durations, feasible_pairs, n_candidates, "coupled", rng)
    elif operator == OP_DESTROY_REPAIR:
        cands = _destroy_repair_candidates(x, sched, graph, durations, feasible_pairs, n_candidates, strength, rng)
    else:
        return x.copy(), sched.fitness, 0.0

    best, best_fit = _best_of_candidates(x, cands, durations, job_tokens, feasible_pairs)
    gain = max(0.0, sched.fitness - best_fit)
    return best, best_fit, gain


# CP-SAT LNS


def _choose_destroy_set(sched: DecodedSchedule, graph: CriticalGraph, feasible_pairs: list[list[tuple[int, int]]], frac: float, min_destroy: int) -> list[int]:
    n_ops = len(sched.sequence)
    k = min(n_ops, max(min_destroy, int(math.ceil(frac * n_ops))))
    scores = _criticality_scores(sched, graph, feasible_pairs)

    # Guarantee critical/bottleneck representation first, then fill by score.
    preferred: list[int] = []
    for i in graph.critical_ops:
        if i not in preferred:
            preferred.append(i)
    for i in range(n_ops):
        if sched.machines[i] == graph.bottleneck_machine or sched.workers[i] == graph.bottleneck_worker:
            if i not in preferred:
                preferred.append(i)
    for i in np.argsort(scores)[::-1]:
        ii = int(i)
        if ii not in preferred:
            preferred.append(ii)
    return preferred[:k]


def _cp_lns_refine(x: np.ndarray, durations: np.ndarray, job_tokens: list[int], feasible_pairs: list[list[tuple[int, int]]], n_machines: int, n_workers: int, time_limit: float, destroy_frac: float, min_destroy: int, seed: int) -> tuple[np.ndarray, float, float]:
    if not HAS_ORTOOLS:
        f = _evaluate_candidate(x, durations, job_tokens, feasible_pairs)
        return x.copy(), f, 0.0

    sched = _decode_schedule(x, durations, job_tokens, feasible_pairs)
    if sched is None:
        f = _evaluate_candidate(x, durations, job_tokens, feasible_pairs)
        return x.copy(), f, 0.0

    graph = _build_critical_graph(sched, job_tokens, n_machines, n_workers)
    destroy = set(_choose_destroy_set(sched, graph, feasible_pairs, destroy_frac, min_destroy))
    n_ops = len(job_tokens)

    horizon = int(max(1, math.ceil(sched.fitness)))
    # Give LNS enough room to rearrange while staying bounded.
    horizon = int(max(horizon, np.sum(sched.durations)))

    model = cp_model.CpModel()
    starts: list[Any] = []
    ends: list[Any] = []
    chosen_pair_bools: dict[tuple[int, int], Any] = {}
    machine_intervals: dict[int, list[Any]] = defaultdict(list)
    worker_intervals: dict[int, list[Any]] = defaultdict(list)

    for op in range(n_ops):
        s = model.NewIntVar(0, horizon, f"s_{op}")
        e = model.NewIntVar(0, horizon, f"e_{op}")
        starts.append(s)
        ends.append(e)

        if op not in destroy:
            m = int(sched.machines[op])
            w = int(sched.workers[op])
            p = int(durations[op, m, w])
            # Keep assignment fixed, but allow timing to shift as the destroyed
            # neighborhood is reoptimized. This is less restrictive than fixing
            # exact incumbent start times and gives CP room to compress idle time.
            interval = model.NewIntervalVar(s, p, e, f"fix_int_{op}")
            machine_intervals[m].append(interval)
            worker_intervals[w].append(interval)
        else:
            lits = []
            for q, (m, w) in enumerate(feasible_pairs[op]):
                p = int(durations[op, m, w])
                lit = model.NewBoolVar(f"x_{op}_{q}")
                interval = model.NewOptionalIntervalVar(s, p, e, lit, f"int_{op}_{q}")
                chosen_pair_bools[(op, q)] = lit
                lits.append(lit)
                machine_intervals[int(m)].append(interval)
                worker_intervals[int(w)].append(interval)
            model.AddExactlyOne(lits)

    # Job precedence.
    for ops in _job_operation_lists(job_tokens).values():
        for a, b in zip(ops[:-1], ops[1:]):
            model.Add(starts[b] >= ends[a])

    # Unary machines and unary workers.
    for intervals in machine_intervals.values():
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)
    for intervals in worker_intervals.values():
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)

    cmax = model.NewIntVar(0, horizon, "cmax")
    model.AddMaxEquality(cmax, ends)
    model.Add(cmax <= int(math.ceil(sched.fitness)))
    model.Minimize(cmax)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.05, float(time_limit))
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = int(seed)
    solver.parameters.log_search_progress = False

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return x.copy(), sched.fitness, 0.0

    new_fit = float(solver.Value(cmax))
    if new_fit >= sched.fitness - 1e-12:
        return x.copy(), sched.fitness, 0.0

    y = x.copy()

    # Convert CP timing back to priority random keys. Ranking by optimized start
    # times gives the imported random-key decoder a strong signal while retaining
    # the original job-token representation.
    cp_starts = np.array([solver.Value(starts[i]) for i in range(n_ops)], dtype=float)
    order = np.argsort(cp_starts + np.arange(n_ops) * 1e-9)
    ranks = np.empty(n_ops, dtype=float)
    ranks[order] = (np.arange(n_ops, dtype=float) + 0.5) / n_ops
    y[:n_ops] = ranks

    # Convert chosen machine-worker alternatives back into assignment keys.
    for op in destroy:
        selected_pair = None
        for q, pair in enumerate(feasible_pairs[op]):
            lit = chosen_pair_bools[(op, q)]
            if solver.Value(lit) == 1:
                selected_pair = pair
                break
        if selected_pair is not None:
            _set_pair_gene(y, op, selected_pair, n_ops, feasible_pairs)

    # Always verify through the original decoder/evaluator before accepting.
    verified = _evaluate_candidate(y, durations, job_tokens, feasible_pairs)
    if verified < sched.fitness - 1e-12:
        return y, verified, sched.fitness - verified
    return x.copy(), sched.fitness, 0.0
