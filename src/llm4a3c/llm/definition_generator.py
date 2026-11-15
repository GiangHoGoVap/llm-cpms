"""Generation of new state and reward (sub-goal) definitions via the
local LLM, with automatic validation against the feasible-state /
feasible-subgoal libraries (Section 3.3: "validated by automatically
mapping each new variable against the feasible-state library").
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from reward.potential import SUBGOAL_LIBRARY, SUBGOAL_DESCRIPTIONS
from state.features import FEATURE_REGISTRY, FEATURE_DESCRIPTIONS

from .ollama_client import OllamaClient
from .prompts import (
    REWARD_SYSTEM_PROMPT,
    STATE_SYSTEM_PROMPT,
    build_reward_definition_prompt,
    build_state_definition_prompt,
)

logger = logging.getLogger(__name__)


@dataclass
class StateDefinitionResult:
    state_vars: list[str]
    rationale: str
    source: str  # "llm" | "fallback"


@dataclass
class RewardDefinitionResult:
    sub_goals: list[str]
    weights: dict[str, float]
    rationale: str
    source: str  # "llm" | "fallback"


def _validate_state_vars(candidate: list[str], fallback: list[str]) -> list[str]:
    valid = [v for v in candidate if v in FEATURE_REGISTRY]
    valid = list(dict.fromkeys(valid))  # de-dupe, preserve order
    return valid if valid else list(fallback)


def _validate_subgoals(
    candidate: list[str], weights: dict, fallback: list[str]
) -> tuple[list[str], dict[str, float]]:
    valid = [s for s in candidate if s in SUBGOAL_LIBRARY]
    valid = list(dict.fromkeys(valid))
    if not valid:
        return list(fallback), {}
    clean_weights = {}
    for name in valid:
        try:
            w = float(weights.get(name, 1.0))
            clean_weights[name] = min(3.0, max(0.1, w))
        except (TypeError, ValueError):
            clean_weights[name] = 1.0
    return valid, clean_weights


def generate_state_definition(
    client: OllamaClient,
    problem_name: str,
    n_jobs: int,
    n_machines: int,
    n_workers: int | None,
    objective_weights: tuple[float, float],
    current_state_vars: list[str],
    training_summary: dict[str, str],
) -> StateDefinitionResult:
    prompt = build_state_definition_prompt(
        problem_name=problem_name,
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_workers=n_workers,
        objective_weights=objective_weights,
        feasible_state_vars=FEATURE_DESCRIPTIONS,
        current_state_vars=current_state_vars,
        training_summary=training_summary,
    )
    try:
        raw = client.generate_json(STATE_SYSTEM_PROMPT, prompt)
        proposed = raw.get("state_vars", [])
        validated = _validate_state_vars(proposed, fallback=current_state_vars)
        return StateDefinitionResult(
            state_vars=validated,
            rationale=str(raw.get("rationale", "")),
            source="llm",
        )
    except Exception as exc:  # noqa: BLE001 - LLM calls can fail in many ways
        logger.warning("LLM state-definition generation failed (%s); keeping current definition.", exc)
        return StateDefinitionResult(state_vars=list(current_state_vars), rationale="fallback: LLM unavailable", source="fallback")


def generate_reward_definition(
    client: OllamaClient,
    problem_name: str,
    n_jobs: int,
    n_machines: int,
    n_workers: int | None,
    objective_weights: tuple[float, float],
    current_subgoals: list[str],
    training_summary: dict[str, str],
) -> RewardDefinitionResult:
    prompt = build_reward_definition_prompt(
        problem_name=problem_name,
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_workers=n_workers,
        objective_weights=objective_weights,
        feasible_subgoals=SUBGOAL_DESCRIPTIONS,
        current_subgoals=current_subgoals,
        training_summary=training_summary,
    )
    try:
        raw = client.generate_json(REWARD_SYSTEM_PROMPT, prompt)
        proposed = raw.get("sub_goals", [])
        weights = raw.get("weights", {}) or {}
        sub_goals, clean_weights = _validate_subgoals(proposed, weights, fallback=current_subgoals)
        return RewardDefinitionResult(
            sub_goals=sub_goals,
            weights=clean_weights,
            rationale=str(raw.get("rationale", "")),
            source="llm",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM reward-definition generation failed (%s); keeping current definition.", exc)
        return RewardDefinitionResult(sub_goals=list(current_subgoals), weights={}, rationale="fallback: LLM unavailable", source="fallback")
