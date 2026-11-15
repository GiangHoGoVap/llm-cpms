"""LLM4A3C closed-loop orchestrator, implementing Fig. 1 of the paper:

    first training?
      yes -> apply initial state/action/reward definitions
      no  -> apply LLM-updated state/reward definitions
    train DRL for one iteration (a batch of episodes)
    summarize results -> LLM proposes new state/reward definitions
      (via the epsilon-greedy exploitation selector, Algorithm 3)
    update env (StateBuilder / PotentialShaper) and, if the state
      dimensionality changed, rebuild the network's input layer
    repeat until the stopping criterion is met
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from problems.instance import FJSPInstance, FJSPWInstance
from reward import BaseRewardCalculator, PotentialShaper, RewardCalculator
from rl.a3c import A3CConfig, A3CTrainer, EpisodeStats
from rl.env import SchedulingEnv
from rl.networks import ActorCritic
from state import DEFAULT_STATE_VARS, StateBuilder

from llm.greedy_selector import GreedyExploitationSelector
from llm.ollama_client import OllamaClient
from metrics.analysis import build_training_summary

logger = logging.getLogger(__name__)


@dataclass
class IterationLog:
    iteration: int
    used_llm: bool
    explored: bool
    state_vars: list[str]
    sub_goals: list[str]
    episode_stats: list[EpisodeStats]
    score: float


@dataclass
class LLM4A3COrchestrator:
    """One orchestrator instance manages the full closed loop for a
    single problem (either a fixed instance or a pool of instances)."""

    instances: list[FJSPInstance | FJSPWInstance]
    problem_name: str
    objective_weights: tuple[float, float] = (0.5, 0.5)
    a3c_config: A3CConfig = field(default_factory=A3CConfig)
    ollama: OllamaClient = field(default_factory=OllamaClient)
    selector: GreedyExploitationSelector = field(default_factory=GreedyExploitationSelector)
    episodes_per_iteration: int = 20
    use_llm: bool = True  # False reproduces the plain-A3C baseline

    def __post_init__(self) -> None:
        self.worker_flexible = isinstance(self.instances[0], FJSPWInstance)
        self.state_vars: list[str] = list(DEFAULT_STATE_VARS)
        self.sub_goals: list[str] = []
        self.sub_goal_weights: dict[str, float] = {}
        self.iteration = 0
        self.logs: list[IterationLog] = []

        self.state_builder = StateBuilder(state_vars=self.state_vars)
        self.reward_calc = self._make_reward_calculator()
        self.envs = [
            SchedulingEnv(inst, self.state_builder, self.reward_calc) for inst in self.instances
        ]
        first_env = self.envs[0]
        self.net = ActorCritic(state_dim=first_env.state_dim, n_actions=first_env.n_actions)
        self.trainer = A3CTrainer(self.envs, self.net, self.a3c_config)

    def _n_workers(self) -> int | None:
        inst = self.instances[0]
        return getattr(inst, "n_workers", None)

    def _make_reward_calculator(self) -> RewardCalculator:
        base = BaseRewardCalculator(w_alpha=self.objective_weights[0], w_beta=self.objective_weights[1])
        shaper = PotentialShaper(subgoal_names=self.sub_goals, weights=self.sub_goal_weights) if self.sub_goals else None
        return RewardCalculator(base=base, potential_shaper=shaper)

    def _apply_new_definitions(self, state_vars: list[str], sub_goals: list[str], weights: dict[str, float]) -> None:
        old_dim = self.state_builder.dim
        self.state_vars = state_vars
        self.sub_goals = sub_goals
        self.sub_goal_weights = weights

        self.state_builder = StateBuilder(state_vars=self.state_vars)
        self.reward_calc = self._make_reward_calculator()
        for env in self.envs:
            env.state_builder = self.state_builder
            env.reward_calculator = self.reward_calc

        if self.state_builder.dim != old_dim:
            logger.info("State dimensionality changed %d -> %d; rebuilding network input layer.", old_dim, self.state_builder.dim)
            self.trainer.rebuild_for_new_state_dim(self.state_builder.dim)

    def run_iteration(self) -> IterationLog:
        stats = self.trainer.train_iteration(self.episodes_per_iteration)
        rewards = [s.reward for s in stats]
        makespans = [s.makespan for s in stats]
        tardiness = [s.tardiness for s in stats]
        summary = build_training_summary(rewards, makespans, tardiness)

        explored = False
        used_llm = False
        if self.use_llm:
            score = self.selector.record(
                self.state_vars, self.sub_goals, self.sub_goal_weights, rewards, makespans, tardiness
            )
            state_result, reward_result, explored = self.selector.select(
                client=self.ollama,
                problem_name=self.problem_name,
                n_jobs=self.instances[0].n_jobs,
                n_machines=self.instances[0].n_machines,
                n_workers=self._n_workers(),
                objective_weights=self.objective_weights,
                current_state_vars=self.state_vars,
                current_sub_goals=self.sub_goals,
                training_summary=summary,
            )
            used_llm = explored
            self._apply_new_definitions(state_result.state_vars, reward_result.sub_goals, reward_result.weights)
        else:
            # Plain-A3C baseline mode: no LLM refinement, definitions frozen.
            score = self.selector.record(
                self.state_vars, self.sub_goals, self.sub_goal_weights, rewards, makespans, tardiness
            )

        log = IterationLog(
            iteration=self.iteration,
            used_llm=used_llm,
            explored=explored,
            state_vars=list(self.state_vars),
            sub_goals=list(self.sub_goals),
            episode_stats=stats,
            score=score,
        )
        self.logs.append(log)
        self.iteration += 1
        return log

    def run(self, n_iterations: int) -> list[IterationLog]:
        for _ in range(n_iterations):
            log = self.run_iteration()
            logger.info(
                "iter=%d used_llm=%s explored=%s state=%s subgoals=%s mean_reward=%.2f mean_makespan=%.2f mean_tardiness=%.2f",
                log.iteration, log.used_llm, log.explored, log.state_vars, log.sub_goals,
                sum(s.reward for s in log.episode_stats) / len(log.episode_stats),
                sum(s.makespan for s in log.episode_stats) / len(log.episode_stats),
                sum(s.tardiness for s in log.episode_stats) / len(log.episode_stats),
            )
        return self.logs
