from __future__ import annotations

from dataclasses import dataclass

from problems.simulation import DispatchRecord, Simulator

from .base import BaseRewardCalculator
from .potential import PotentialShaper, SUBGOAL_LIBRARY, SUBGOAL_DESCRIPTIONS

__all__ = [
    "BaseRewardCalculator",
    "PotentialShaper",
    "SUBGOAL_LIBRARY",
    "SUBGOAL_DESCRIPTIONS",
    "RewardCalculator",
]


@dataclass
class RewardCalculator:
    """Combines the base reward (Eqs. 21-24) with optional LLM-driven
    potential-based shaping (Eqs. 26-27). With `potential_shaper=None`
    this reduces to the plain A3C baseline reward used for scenario S1
    / the ablation "A3C" columns in the paper."""

    base: BaseRewardCalculator
    potential_shaper: PotentialShaper | None = None

    def reset(self) -> None:
        self.base.reset()
        if self.potential_shaper is not None:
            self.potential_shaper.reset()

    def compute(
        self,
        sim_before: Simulator,
        sim_after: Simulator,
        decision: DispatchRecord,
        makespan_before: float,
        makespan_after: float,
    ) -> float:
        r_t, _, _ = self.base.compute(sim_before, sim_after, decision, makespan_before, makespan_after)
        if self.potential_shaper is not None:
            r_t = self.potential_shaper.shape(sim_after, decision, r_t)
        return r_t
