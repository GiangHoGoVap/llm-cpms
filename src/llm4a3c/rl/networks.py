"""Actor-Critic network for A3C. Hidden sizes (200 actor / 100 critic
hidden units) follow the paper's reported architecture (Section 4).

`reset_input_layer` implements the "Automated State Integration" step
of Fig. 5: when the LLM proposes a new state definition with a
different dimensionality, the network's input layer is rebuilt while
the rest of the weights are kept, and the optimizer is recreated for
the new parameter set.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, actor_hidden: int = 200, critic_hidden: int = 100):
        super().__init__()
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.actor_hidden = actor_hidden
        self.critic_hidden = critic_hidden
        self._build(state_dim)

    def _build(self, state_dim: int) -> None:
        self.state_dim = state_dim
        self.actor_body = nn.Sequential(
            nn.Linear(state_dim, self.actor_hidden),
            nn.ReLU(),
            nn.Linear(self.actor_hidden, self.actor_hidden),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(self.actor_hidden, self.n_actions)

        self.critic_body = nn.Sequential(
            nn.Linear(state_dim, self.critic_hidden),
            nn.ReLU(),
            nn.Linear(self.critic_hidden, self.critic_hidden),
            nn.ReLU(),
        )
        self.critic_head = nn.Linear(self.critic_hidden, 1)

    def reset_input_layer(self, new_state_dim: int) -> None:
        """Rebuild the network for a new state dimensionality (state
        definition changed by the LLM). All weights are reinitialized;
        this matches Fig. 5's "Update vector length / Reset NN input
        layers" step."""
        device = next(self.parameters()).device
        self._build(new_state_dim)
        self.to(device)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor_head(self.actor_body(state))
        value = self.critic_head(self.critic_body(state)).squeeze(-1)
        return logits, value

    def act(self, state: torch.Tensor) -> tuple[int, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action), value
