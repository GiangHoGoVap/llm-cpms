"""LLM exploitation selector governed by a greedy (epsilon-greedy)
policy, external to the LLM itself (Algorithm 3 / Section 3.4.1).

With probability epsilon: explore -> ask the LLM for new state/reward
definitions. With probability 1-epsilon: exploit -> replay the
best-performing definition seen so far in `state_history` /
`reward_history`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from metrics.analysis import evaluation_score

from .definition_generator import (
    OllamaClient,
    RewardDefinitionResult,
    StateDefinitionResult,
    generate_reward_definition,
    generate_state_definition,
)


@dataclass
class HistoryEntry:
    state_vars: list[str]
    sub_goals: list[str]
    weights: dict[str, float]
    score: float


@dataclass
class GreedyExploitationSelector:
    epsilon: float = 0.3
    epsilon_decay: float = 0.95
    epsilon_min: float = 0.05
    history: list[HistoryEntry] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)

    def record(
        self,
        state_vars: list[str],
        sub_goals: list[str],
        weights: dict[str, float],
        rewards: list[float],
        makespans: list[float],
        tardiness: list[float],
    ) -> float:
        score = evaluation_score(rewards, makespans, tardiness)
        self.history.append(
            HistoryEntry(state_vars=list(state_vars), sub_goals=list(sub_goals), weights=dict(weights), score=score)
        )
        return score

    def best_historical(self) -> HistoryEntry | None:
        if not self.history:
            return None
        return max(self.history, key=lambda h: h.score)

    def select(
        self,
        client: OllamaClient,
        problem_name: str,
        n_jobs: int,
        n_machines: int,
        n_workers: int | None,
        objective_weights: tuple[float, float],
        current_state_vars: list[str],
        current_sub_goals: list[str],
        training_summary: dict[str, str],
    ) -> tuple[StateDefinitionResult, RewardDefinitionResult, bool]:
        """Returns (state_result, reward_result, explored)."""
        explore = self.rng.random() < self.epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        if explore or not self.history:
            state_result = generate_state_definition(
                client, problem_name, n_jobs, n_machines, n_workers, objective_weights,
                current_state_vars, training_summary,
            )
            reward_result = generate_reward_definition(
                client, problem_name, n_jobs, n_machines, n_workers, objective_weights,
                current_sub_goals, training_summary,
            )
            return state_result, reward_result, True

        best = self.best_historical()
        assert best is not None
        state_result = StateDefinitionResult(state_vars=list(best.state_vars), rationale="exploit: best historical", source="fallback")
        reward_result = RewardDefinitionResult(sub_goals=list(best.sub_goals), weights=dict(best.weights), rationale="exploit: best historical", source="fallback")
        return state_result, reward_result, False
