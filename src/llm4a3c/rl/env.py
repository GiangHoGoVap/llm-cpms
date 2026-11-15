"""RL environment for FJSP / FJSP-W. Wraps `problems.Simulator` with a
pluggable state definition (`StateBuilder`) and reward definition
(`RewardCalculator`), so the LLM4RL loop can swap either between DRL
training iterations without touching the simulator itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from problems.dispatching_rules import HybridRule, build_hsr_action_space
from problems.instance import FJSPInstance, FJSPWInstance
from problems.simulation import DispatchRecord, Simulator
from reward import RewardCalculator
from state import StateBuilder


def _peek_record(sim: Simulator, job: int, op_index: int) -> DispatchRecord:
    """A zero-duration, not-yet-dispatched placeholder record used only to
    evaluate state features before any real action has been taken."""
    return DispatchRecord(
        t=sim.t,
        job=job,
        op_index=op_index,
        machine=-1,
        worker=None,
        start=float(sim.t),
        finish=float(sim.t),
        hsr_index=-1,
    )


@dataclass
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    info: dict


class SchedulingEnv:
    def __init__(
        self,
        instance: FJSPInstance | FJSPWInstance,
        state_builder: StateBuilder,
        reward_calculator: RewardCalculator,
    ):
        self.instance = instance
        self.worker_flexible = isinstance(instance, FJSPWInstance)
        self.state_builder = state_builder
        self.reward_calculator = reward_calculator
        self.actions: list[HybridRule] = build_hsr_action_space(
            worker_flexible=self.worker_flexible
        )
        self.sim = Simulator(instance)

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    @property
    def state_dim(self) -> int:
        return self.state_builder.dim

    def reset(self) -> np.ndarray:
        self.sim.reset()
        self.reward_calculator.reset()
        return self._current_state()

    def _current_state(self) -> np.ndarray:
        if self.sim.history:
            last_decision = self.sim.history[-1]
        elif not self.sim.done and self.sim.unfinished_jobs():
            # No dispatch has happened yet: build a virtual "peek" record
            # from the first candidate job so state features are still
            # well-defined before any action is taken.
            job = self.sim.unfinished_jobs()[0]
            op_index = self.sim.op_ptr[job]
            last_decision = _peek_record(self.sim, job, op_index)
        else:
            return np.zeros(self.state_builder.dim, dtype=np.float32)
        return self.state_builder.build(self.sim, last_decision)

    def step(self, action_index: int) -> StepResult:
        if self.sim.done:
            raise RuntimeError("step() called on a finished episode; call reset()")

        rule = self.actions[action_index]
        makespan_before = self.sim.current_makespan()

        # Snapshot minimal "before" info needed for the reward calc without
        # deep-copying the whole simulator (reward funcs only read sim_before
        # counters that are still valid pre-step, so we pass `self.sim`
        # itself evaluated eagerly before calling `step`).
        due_dates_ref = self.instance.due_dates
        t_before = self.sim.t
        unfinished_before = self.sim.unfinished_jobs()

        decision = self.sim.step(rule)
        makespan_after = self.sim.current_makespan()

        reward = self.reward_calculator.compute(
            sim_before=_BeforeView(self.sim, t_before, unfinished_before, due_dates_ref),
            sim_after=self.sim,
            decision=decision,
            makespan_before=makespan_before,
            makespan_after=makespan_after,
        )

        state = self._current_state()
        done = self.sim.done
        info = {
            "makespan": makespan_after,
            "tardiness": self.sim.total_tardiness(),
            "decision": decision,
        }
        return StepResult(state=state, reward=reward, done=done, info=info)


class _BeforeView:
    """Cheap read-only shim exposing the subset of `Simulator` methods the
    reward calculator needs, evaluated at pre-step values, without a full
    deep copy of the simulator on every step."""

    def __init__(self, sim: Simulator, t_before: int, unfinished_before: list[int], due_dates):
        self._sim = sim
        self.t = t_before
        self._unfinished_before = unfinished_before
        self.instance = sim.instance

    def unfinished_jobs(self) -> list[int]:
        return self._unfinished_before

    def remaining_proc_time(self, job: int) -> float:
        # RP_i computed against op pointers as they stood *before* this
        # step's dispatch: since only `job`'s own pointer changes during a
        # step, and reward only queries RP_i for the job just dispatched
        # (still valid pre-increment) or for jobs unaffected by this step,
        # this is exact.
        op_ptr = self._sim.op_ptr[job]
        if job == self._sim.history[-1].job:
            op_ptr = self._sim.history[-1].op_index  # pre-increment pointer
        ops = self._sim.instance.jobs[job]
        return sum(self._sim._avg_time(job, j) for j in range(op_ptr, len(ops)))
