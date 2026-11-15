"""StateBuilder assembles the continuous state vector s_t (Eq. 12) from
a *named* list of features. This indirection is what lets the LLM
module change the state definition between DRL training iterations
(Section 3.4.2 / Fig. 5): swap `state_vars`, call
`StateBuilder.dim` to get the new input dimensionality, and reset the
policy/value network's input layer accordingly (see `rl/networks.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from problems.simulation import DispatchRecord, Simulator

from .features import FEATURE_REGISTRY, FEATURE_DESCRIPTIONS, DEFAULT_STATE_VARS


@dataclass
class StateBuilder:
    state_vars: list[str] = field(default_factory=lambda: list(DEFAULT_STATE_VARS))

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        unknown = [v for v in self.state_vars if v not in FEATURE_REGISTRY]
        if unknown:
            raise ValueError(
                f"Unknown state variable(s) {unknown}; known: {sorted(FEATURE_REGISTRY)}"
            )
        if not self.state_vars:
            raise ValueError("state_vars must not be empty")

    @property
    def dim(self) -> int:
        return len(self.state_vars)

    def build(self, sim: Simulator, decision: DispatchRecord) -> np.ndarray:
        return np.array(
            [FEATURE_REGISTRY[name](sim, decision) for name in self.state_vars],
            dtype=np.float32,
        )

    def describe(self) -> dict[str, str]:
        return {v: FEATURE_DESCRIPTIONS[v] for v in self.state_vars}

    def with_vars(self, new_vars: list[str]) -> "StateBuilder":
        return StateBuilder(state_vars=list(new_vars))
