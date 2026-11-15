"""Problem instances for the Flexible Job-shop Scheduling Problem (FJSP)
and its worker-flexible extension (FJSP-W), following the setup in
Section 3.1 / 4.2 of Hong & Li (2026), "Large language model driven
adaptive deep reinforcement learning with dynamic definition refinement
for flexible job shop scheduling problem", Applied Soft Computing 186.

Notation mirrors Table 2 of the paper:
    i  job index
    j  operation index within a job
    k  machine index
    Mij  feasible-machine list for operation j of job i
    pijk processing time of operation j of job i on machine k

FJSP-W adds a worker dimension w (dual-resource assignment): every
operation must be executed by a (machine, worker) pair drawn from a
feasible set, mirroring the encoding used in the reference solver
(`durations[op, machine, worker]`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Operation:
    """A single operation belonging to a job.

    `machine_times` maps machine_id -> processing time (only feasible
    machines are present, i.e. this *is* Mij).
    """

    job: int
    op_index: int
    machine_times: dict[int, float]

    @property
    def feasible_machines(self) -> list[int]:
        return list(self.machine_times.keys())

    def shortest_time(self) -> float:
        return min(self.machine_times.values())

    def average_time(self) -> float:
        return float(np.mean(list(self.machine_times.values())))


@dataclass
class WorkerOperation(Operation):
    """FJSP-W operation: processing time additionally depends on the
    worker assigned. `pair_times` maps (machine_id, worker_id) -> time.
    `machine_times` is kept in sync as the best (shortest) time per
    machine so that machine-only rules (DPR-3/5) still work unmodified.
    """

    pair_times: dict[tuple[int, int], float] = field(default_factory=dict)

    @property
    def feasible_pairs(self) -> list[tuple[int, int]]:
        return list(self.pair_times.keys())

    def workers_for_machine(self, machine: int) -> list[int]:
        return [w for (m, w) in self.pair_times if m == machine]

    def time_for(self, machine: int, worker: int) -> float:
        return self.pair_times[(machine, worker)]


@dataclass
class FJSPInstance:
    n_jobs: int
    n_machines: int
    jobs: list[list[Operation]]  # jobs[i] = ordered list of operations
    due_dates: np.ndarray  # d_i, shape (n_jobs,)
    name: str = "fjsp"

    @property
    def n_ops_total(self) -> int:
        return sum(len(ops) for ops in self.jobs)


@dataclass
class FJSPWInstance:
    """Standalone dataclass (not a subclass of FJSPInstance) to avoid
    dataclass field-ordering issues; shares the same shape/semantics."""

    n_jobs: int
    n_machines: int
    n_workers: int
    jobs: list[list[WorkerOperation]]
    due_dates: np.ndarray
    name: str = "fjspw"

    @property
    def n_ops_total(self) -> int:
        return sum(len(ops) for ops in self.jobs)


def _sample_machine_set(n_machines: int, rng: np.random.Generator) -> list[int]:
    """Number of available machines per operation ~ U[0, M]; paper
    describes this as U[0, M] but at least one machine must be feasible.
    """
    n_avail = int(rng.integers(1, n_machines + 1))
    return sorted(rng.choice(n_machines, size=n_avail, replace=False).tolist())


def generate_fjsp_instance(
    n_jobs: int,
    n_machines: int,
    ops_per_job: int | tuple[int, int] = (2, 8),
    due_date_tightness: float = 1.5,
    proc_time_range: tuple[int, int] = (1, 20),
    seed: int | None = None,
    name: str = "fjsp",
) -> FJSPInstance:
    """Random FJSP instance following the paper's Section 4.2 setup:
    processing times ~ U[1,20]; due date_i = f * average total
    processing time across operations of job i, with f the due-date
    tightness factor (halved for the "urgent order" scenario S2).
    """
    rng = np.random.default_rng(seed)
    jobs: list[list[Operation]] = []
    due_dates = np.zeros(n_jobs)

    for i in range(n_jobs):
        if isinstance(ops_per_job, tuple):
            n_ops = int(rng.integers(ops_per_job[0], ops_per_job[1] + 1))
        else:
            n_ops = ops_per_job
        ops: list[Operation] = []
        avg_total = 0.0
        for j in range(n_ops):
            machines = _sample_machine_set(n_machines, rng)
            times = {
                m: int(rng.integers(proc_time_range[0], proc_time_range[1] + 1))
                for m in machines
            }
            ops.append(Operation(job=i, op_index=j, machine_times=times))
            avg_total += float(np.mean(list(times.values())))
        jobs.append(ops)
        due_dates[i] = due_date_tightness * avg_total

    return FJSPInstance(
        n_jobs=n_jobs, n_machines=n_machines, jobs=jobs, due_dates=due_dates, name=name
    )


def generate_fjspw_instance(
    n_jobs: int,
    n_machines: int,
    n_workers: int,
    ops_per_job: int | tuple[int, int] = (2, 8),
    due_date_tightness: float = 1.5,
    proc_time_range: tuple[int, int] = (1, 20),
    seed: int | None = None,
    name: str = "fjspw",
) -> FJSPWInstance:
    """Random FJSP-W instance. Each operation gets a feasible machine
    set as in FJSP, and for every feasible machine a feasible worker
    subset is drawn; processing time depends on the (machine, worker)
    pair, following the dual-resource encoding used in the reference
    solver (`durations[op, machine, worker]`).
    """
    rng = np.random.default_rng(seed)
    jobs: list[list[WorkerOperation]] = []
    due_dates = np.zeros(n_jobs)

    for i in range(n_jobs):
        if isinstance(ops_per_job, tuple):
            n_ops = int(rng.integers(ops_per_job[0], ops_per_job[1] + 1))
        else:
            n_ops = ops_per_job
        ops: list[WorkerOperation] = []
        avg_total = 0.0
        for j in range(n_ops):
            machines = _sample_machine_set(n_machines, rng)
            pair_times: dict[tuple[int, int], float] = {}
            for m in machines:
                n_avail_workers = int(rng.integers(1, n_workers + 1))
                workers = sorted(
                    rng.choice(n_workers, size=n_avail_workers, replace=False).tolist()
                )
                for w in workers:
                    pair_times[(m, w)] = int(
                        rng.integers(proc_time_range[0], proc_time_range[1] + 1)
                    )
            machine_times = {
                m: min(t for (mm, _), t in pair_times.items() if mm == m)
                for m in machines
            }
            ops.append(
                WorkerOperation(
                    job=i, op_index=j, machine_times=machine_times, pair_times=pair_times
                )
            )
            avg_total += float(np.mean(list(machine_times.values())))
        jobs.append(ops)
        due_dates[i] = due_date_tightness * avg_total

    return FJSPWInstance(
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_workers=n_workers,
        jobs=jobs,
        due_dates=due_dates,
        name=name,
    )


def apply_bottleneck_scenario(
    instance: FJSPInstance, bottleneck_machine: int, scale: float = 2.0, seed: int | None = None
) -> FJSPInstance:
    """Scenario S3 from the paper: processing time at a specific
    workstation is doubled (linear expansion of U[1,20]).
    """
    rng = np.random.default_rng(seed)
    for ops in instance.jobs:
        for op in ops:
            if bottleneck_machine in op.machine_times:
                lo, hi = 1, 20
                op.machine_times[bottleneck_machine] = int(
                    rng.integers(lo, hi + 1) * scale
                )
            if isinstance(op, WorkerOperation):
                for (m, w) in list(op.pair_times.keys()):
                    if m == bottleneck_machine:
                        op.pair_times[(m, w)] = int(rng.integers(1, 21) * scale)
    return instance
