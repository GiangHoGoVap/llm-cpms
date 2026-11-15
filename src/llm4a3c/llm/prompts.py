"""Structured prompts for the LLM definition-refinement module,
matching Fig. 4's four-part prompt structure:
  (i) system environment definition
  (ii) problem definition
  (iii) feasible state list / sub-goal generation rules
  (iv) additional (output-format) constraints
"""
from __future__ import annotations

import json


STATE_SYSTEM_PROMPT = (
    "You are a reinforcement-learning state-design assistant for a flexible "
    "job-shop scheduling agent. You propose which state variables the agent "
    "should observe, choosing only from a fixed feasible list. Respond with "
    "STRICT JSON only, matching the requested schema, no prose, no markdown."
)

REWARD_SYSTEM_PROMPT = (
    "You are a reinforcement-learning reward-design assistant for a flexible "
    "job-shop scheduling agent. You propose sub-goals used to build a "
    "potential-based shaping reward, choosing only from a fixed feasible "
    "list. Respond with STRICT JSON only, matching the requested schema, no "
    "prose, no markdown."
)


def build_state_definition_prompt(
    problem_name: str,
    n_jobs: int,
    n_machines: int,
    n_workers: int | None,
    objective_weights: tuple[float, float],
    feasible_state_vars: dict[str, str],
    current_state_vars: list[str],
    training_summary: dict[str, str],
) -> str:
    """(i) system/problem definition, (ii) feasible state list, (iii)
    training-result summary, (iv) output-format constraint."""
    payload = {
        "system_environment": {
            "problem": problem_name,
            "n_jobs": n_jobs,
            "n_machines": n_machines,
            "n_workers": n_workers,
            "objective": "minimize weighted sum of makespan and total tardiness",
            "objective_weights": {"w_makespan": objective_weights[0], "w_tardiness": objective_weights[1]},
        },
        "feasible_state_variables": feasible_state_vars,
        "current_state_variables": current_state_vars,
        "recent_training_result_summary": training_summary,
        "instructions": (
            "Propose a revised list of state variable names for the next DRL "
            "training iteration. Prefer keeping variables that seem to be "
            "helping (based on the training summary) and add at most 2 new "
            "variables from the feasible list that could help the agent "
            "reduce makespan/tardiness given the current trends. Use ONLY "
            "variable names that appear in feasible_state_variables."
        ),
        "output_schema": {
            "state_vars": ["<variable_name>", "..."],
            "rationale": "<one or two sentences>",
        },
    }
    return json.dumps(payload)


def build_reward_definition_prompt(
    problem_name: str,
    n_jobs: int,
    n_machines: int,
    n_workers: int | None,
    objective_weights: tuple[float, float],
    feasible_subgoals: dict[str, str],
    current_subgoals: list[str],
    training_summary: dict[str, str],
) -> str:
    payload = {
        "system_environment": {
            "problem": problem_name,
            "n_jobs": n_jobs,
            "n_machines": n_machines,
            "n_workers": n_workers,
            "objective": "minimize weighted sum of makespan and total tardiness",
            "objective_weights": {"w_makespan": objective_weights[0], "w_tardiness": objective_weights[1]},
        },
        "feasible_subgoals": feasible_subgoals,
        "current_subgoals": current_subgoals,
        "recent_training_result_summary": training_summary,
        "instructions": (
            "Propose a revised list of sub-goal names for potential-based "
            "reward shaping in the next DRL training iteration, and an "
            "optional per-sub-goal weight in [0.1, 3.0]. Use ONLY sub-goal "
            "names that appear in feasible_subgoals."
        ),
        "output_schema": {
            "sub_goals": ["<subgoal_name>", "..."],
            "weights": {"<subgoal_name>": "<float>"},
            "rationale": "<one or two sentences>",
        },
    }
    return json.dumps(payload)
