"""Base immediate reward, Eqs. (21)-(24) / Algorithm 2 of the paper.

Interpretation note (the paper's pseudocode references a not-yet-made
"t+1" decision, which is not causal as written): we compute the reward
for a transition retrospectively, i.e. once the dispatch that produced
s_{t+1} from s_t is known. Concretely, for the dispatch that just
happened ("current"), we compare against the *previous* dispatch
("prev") wherever the paper compares step t to step t+1:

    r_makespan = Pmin(prev) - Pmin(curr) + (Cmax(before) - Cmax(after))
    TRP(curr)  = d_i(curr) - t(before) - RP_i(before dispatch)
    r_tardiness:
        -TRP(curr)                         if TRP(curr) <= 0
        100                                 if d_i(curr) == Dmin(before)
        Davg(before) - d_i(curr)            otherwise
    r_t = w_alpha * r_makespan + w_beta * r_tardiness

This keeps the two-part structure (makespan improvement + due-date
urgency shaping) of Eqs. (21)-(24) while being well-defined causally.
"""
from __future__ import annotations

from dataclasses import dataclass

from problems.simulation import DispatchRecord, Simulator


@dataclass
class BaseRewardCalculator:
    w_alpha: float = 0.5  # weight for makespan reward
    w_beta: float = 0.5  # weight for tardiness reward
    _prev_pmin: float | None = None

    def reset(self) -> None:
        self._prev_pmin = None

    def compute(
        self,
        sim_before: Simulator,
        sim_after: Simulator,
        decision: DispatchRecord,
        makespan_before: float,
        makespan_after: float,
    ) -> tuple[float, float, float]:
        """Returns (r_t, r_makespan, r_tardiness)."""
        op = sim_before.instance.jobs[decision.job][decision.op_index]
        p_min_curr = op.shortest_time()
        p_min_prev = self._prev_pmin if self._prev_pmin is not None else p_min_curr

        r_makespan = (p_min_prev - p_min_curr) + (makespan_before - makespan_after)

        due_date = float(sim_before.instance.due_dates[decision.job])
        rp_i_before = sim_before.remaining_proc_time(decision.job)
        t_rp_curr = due_date - sim_before.t - rp_i_before

        unfinished_before = sim_before.unfinished_jobs()
        d_min_before = (
            min(sim_before.instance.due_dates[i] for i in unfinished_before)
            if unfinished_before
            else due_date
        )
        d_avg_before = (
            sum(sim_before.instance.due_dates[i] for i in unfinished_before) / len(unfinished_before)
            if unfinished_before
            else due_date
        )

        if t_rp_curr <= 0:
            r_tardiness = -t_rp_curr
        elif due_date == d_min_before:
            r_tardiness = 100.0
        else:
            r_tardiness = d_avg_before - due_date

        self._prev_pmin = p_min_curr
        r_t = self.w_alpha * r_makespan + self.w_beta * r_tardiness
        return float(r_t), float(r_makespan), float(r_tardiness)
