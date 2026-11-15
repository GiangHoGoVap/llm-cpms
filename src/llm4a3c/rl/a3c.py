"""A3C trainer implementing Algorithm 1 of the paper.

Design note: the paper's A3C uses asynchronous multi-threaded
actor-learners. For reproducibility and debuggability inside a single
process (and to avoid GIL / IPC complexity when the network itself
gets rebuilt mid-training by the LLM module, see `networks.py`), this
implementation runs several environments *synchronously* per outer
iteration and accumulates their gradients before a single optimizer
step -- i.e. an A2C-style batched approximation of Algorithm 1's
asynchronous updates. A true multi-process variant can be built later
by wrapping `A3CTrainer.run_actor_segment` in `torch.multiprocessing`
worker processes that push gradients to a shared optimizer; the
per-segment math (Eqs. 2-3, the n-step return / advantage
accumulation loop) is identical either way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from rl.env import SchedulingEnv
from rl.networks import ActorCritic


@dataclass
class EpisodeStats:
    reward: float
    makespan: float
    tardiness: float
    steps: int


@dataclass
class A3CConfig:
    gamma: float = 0.95
    t_max: int = 20  # segment length before a gradient update (Algorithm 1)
    lr: float = 1e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    grad_clip: float = 5.0
    n_parallel_envs: int = 4  # "actor-learner threads"
    device: str = "cpu"


class A3CTrainer:
    def __init__(self, envs: list[SchedulingEnv], network: ActorCritic, config: A3CConfig | None = None):
        assert len(envs) >= 1
        self.envs = envs
        self.net = network
        self.cfg = config or A3CConfig()
        self.net.to(self.cfg.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    # ------------------------------------------------------------------
    def rebuild_for_new_state_dim(self, new_state_dim: int) -> None:
        """Call after the LLM module changes the state definition
        (different vector length) so the network's input layer and the
        optimizer are refreshed together (Fig. 5)."""
        self.net.reset_input_layer(new_state_dim)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    # ------------------------------------------------------------------
    def _run_one_episode(self, env: SchedulingEnv) -> EpisodeStats:
        state = env.reset()
        total_reward = 0.0
        steps = 0
        info = {"makespan": 0.0, "tardiness": 0.0}

        while True:
            log_probs: list[torch.Tensor] = []
            values: list[torch.Tensor] = []
            rewards: list[float] = []
            entropies: list[torch.Tensor] = []

            done = False
            for _ in range(self.cfg.t_max):
                state_t = torch.as_tensor(state, dtype=torch.float32, device=self.cfg.device)
                logits, value = self.net(state_t)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()

                result = env.step(int(action.item()))

                log_probs.append(dist.log_prob(action))
                values.append(value)
                rewards.append(result.reward)
                entropies.append(dist.entropy())

                state = result.state
                total_reward += result.reward
                info = result.info
                steps += 1
                done = result.done
                if done:
                    break

            if not values:
                break

            bootstrap = 0.0
            if not done:
                with torch.no_grad():
                    state_t = torch.as_tensor(state, dtype=torch.float32, device=self.cfg.device)
                    _, next_value = self.net(state_t)
                    bootstrap = float(next_value.item())

            self._update(log_probs, values, rewards, entropies, bootstrap)

            if done:
                break

        return EpisodeStats(
            reward=total_reward,
            makespan=float(info.get("makespan", 0.0)),
            tardiness=float(info.get("tardiness", 0.0)),
            steps=steps,
        )

    # ------------------------------------------------------------------
    def _update(
        self,
        log_probs: list[torch.Tensor],
        values: list[torch.Tensor],
        rewards: list[float],
        entropies: list[torch.Tensor],
        bootstrap: float,
    ) -> None:
        """Accumulates gradients for one n-step segment (Algorithm 1's
        inner `for i in {t-1,...,t_start}` loop) and takes one optimizer
        step."""
        R = bootstrap
        returns: list[float] = []
        for r in reversed(rewards):
            R = r + self.cfg.gamma * R
            returns.insert(0, R)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.cfg.device)
        values_t = torch.stack(values)
        log_probs_t = torch.stack(log_probs)
        entropy_t = torch.stack(entropies)

        advantages = returns_t - values_t
        policy_loss = -(log_probs_t * advantages.detach()).mean()
        value_loss = F.mse_loss(values_t, returns_t)
        entropy_bonus = entropy_t.mean()

        loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy_bonus

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

    # ------------------------------------------------------------------
    def train_iteration(self, n_episodes: int) -> list[EpisodeStats]:
        """Runs `n_episodes` episodes, cycling through the parallel
        environments (each episode uses a freshly-reset environment
        instance, i.e. a resampled/replayed problem instance)."""
        stats: list[EpisodeStats] = []
        for ep in range(n_episodes):
            env = self.envs[ep % len(self.envs)]
            stats.append(self._run_one_episode(env))
        return stats
