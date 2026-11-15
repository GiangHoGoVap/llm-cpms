"""Decision-epoch simulator for FJSP / FJSP-W.

Matches the DES abstraction of Section 3.1/Fig. 2 of the paper, but
implemented as a discrete decision-step process: at every step exactly
one (job, operation) is dispatched to a (machine[, worker]) chosen by
the HSR rule selected by the RL agent, mirroring `tau_sys(t) = t`
(Eq. 11) where t is literally the decision-step counter.

Design note / assumption (paper is not fully explicit on this point):
"remaining processing time" RP_i for a job is computed as the sum,
over its not-yet-dispatched operations, of the *average* processing
time across feasible machines (consistent with how P_rem(t) in Eq. 7
is defined using an average over M_ij). "Estimated completion time"
c_i for a still-unfinished job (needed by DPR-1/DPR-2 and by the
reward's tardiness term) is estimated as `t + RP_i`; once a job
finishes, its true completion time is used instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .dispatching_rules import DecisionContext, HybridRule
from .instance import FJSPInstance, FJSPWInstance, Operation, WorkerOperation


@dataclass
class DispatchRecord:
    t: int
    job: int
    op_index: int
    machine: int
    worker: int | None
    start: float
    finish: float
    hsr_index: int


class Simulator:
    """Stateful, single-episode simulator. Call `reset()` then `step()`
    repeatedly until `done` is True."""

    def __init__(self, instance: FJSPInstance | FJSPWInstance):
        self.instance = instance
        self.worker_flexible = isinstance(instance, FJSPWInstance)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        inst = self.instance
        self.t = 0
        self.op_ptr = [0] * inst.n_jobs
        self.job_ready_time = [0.0] * inst.n_jobs
        self.completion_time: list[float | None] = [None] * inst.n_jobs
        self.machine_free_at = [0.0] * inst.n_machines
        self.worker_free_at = (
            [0.0] * inst.n_workers if self.worker_flexible else None
        )
        self.total_ops = inst.n_ops_total
        self.finished_ops = 0
        self.done = False
        self.history: list[DispatchRecord] = []
        # Cache of average remaining processing time per job, refreshed lazily.
        self._avg_op_time_cache: dict[tuple[int, int], float] = {}

    # ------------------------------------------------------------------
    def unfinished_jobs(self) -> list[int]:
        return [
            i
            for i in range(self.instance.n_jobs)
            if self.op_ptr[i] < len(self.instance.jobs[i])
        ]

    def _avg_time(self, job: int, op_index: int) -> float:
        key = (job, op_index)
        if key not in self._avg_op_time_cache:
            op = self.instance.jobs[job][op_index]
            self._avg_op_time_cache[key] = op.average_time()
        return self._avg_op_time_cache[key]

    def remaining_proc_time(self, job: int) -> float:
        """RP_i: sum of average processing times over not-yet-dispatched
        operations of job i."""
        ops = self.instance.jobs[job]
        return sum(self._avg_time(job, j) for j in range(self.op_ptr[job], len(ops)))

    def estimated_completion(self, job: int) -> float:
        if self.completion_time[job] is not None:
            return self.completion_time[job]
        return self.t + self.remaining_proc_time(job)

    def current_makespan(self) -> float:
        finished = [c for c in self.completion_time if c is not None]
        running = self.machine_free_at
        candidates = finished + list(running)
        return max(candidates) if candidates else 0.0

    def total_tardiness(self) -> float:
        return sum(
            max(0.0, self.estimated_completion(i) - self.instance.due_dates[i])
            for i in range(self.instance.n_jobs)
        )

    # ------------------------------------------------------------------
    def build_context(self) -> DecisionContext:
        inst = self.instance
        candidates = self.unfinished_jobs()
        due_dates = {i: float(inst.due_dates[i]) for i in candidates}
        remaining_proc = {i: self.remaining_proc_time(i) for i in candidates}
        tardiness_now = {
            i: max(0.0, self.estimated_completion(i) - due_dates[i]) for i in candidates
        }
        current_op_machine_times = {
            i: dict(inst.jobs[i][self.op_ptr[i]].machine_times) for i in candidates
        }
        machine_idle_time = {
            m: max(0.0, self.t - self.machine_free_at[m]) for m in range(inst.n_machines)
        }
        machine_free_at = dict(enumerate(self.machine_free_at))

        current_op_pair_times = None
        worker_idle_time = None
        worker_free_at = None
        if self.worker_flexible:
            current_op_pair_times = {
                i: dict(inst.jobs[i][self.op_ptr[i]].pair_times) for i in candidates  # type: ignore[union-attr]
            }
            worker_idle_time = {
                w: max(0.0, self.t - self.worker_free_at[w])
                for w in range(inst.n_workers)  # type: ignore[union-attr]
            }
            worker_free_at = dict(enumerate(self.worker_free_at))

        return DecisionContext(
            t=self.t,
            candidate_jobs=candidates,
            due_dates=due_dates,
            remaining_proc_time=remaining_proc,
            tardiness_now=tardiness_now,
            current_op_machine_times=current_op_machine_times,
            machine_idle_time=machine_idle_time,
            machine_free_at=machine_free_at,
            current_op_pair_times=current_op_pair_times,
            worker_idle_time=worker_idle_time,
            worker_free_at=worker_free_at,
        )

    # ------------------------------------------------------------------
    def step(self, rule: HybridRule) -> DispatchRecord:
        if self.done:
            raise RuntimeError("step() called after episode finished")

        ctx = self.build_context()
        job, machine, worker = rule.select(ctx)
        op = self.instance.jobs[job][self.op_ptr[job]]

        if self.worker_flexible:
            assert worker is not None and isinstance(op, WorkerOperation)
            duration = op.time_for(machine, worker)
            start = max(self.job_ready_time[job], self.machine_free_at[machine], self.worker_free_at[worker])
        else:
            duration = op.machine_times[machine]
            start = max(self.job_ready_time[job], self.machine_free_at[machine])

        finish = start + duration
        self.machine_free_at[machine] = finish
        if self.worker_flexible:
            self.worker_free_at[worker] = finish
        self.job_ready_time[job] = finish

        record = DispatchRecord(
            t=self.t,
            job=job,
            op_index=self.op_ptr[job],
            machine=machine,
            worker=worker,
            start=start,
            finish=finish,
            hsr_index=rule.index,
        )
        self.history.append(record)

        self.op_ptr[job] += 1
        self.finished_ops += 1
        if self.op_ptr[job] == len(self.instance.jobs[job]):
            self.completion_time[job] = finish

        self.t += 1
        self.done = self.finished_ops == self.total_ops
        return record
