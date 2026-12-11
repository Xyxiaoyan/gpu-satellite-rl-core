"""Torch PPO with the same five-observation, tanh-Gaussian policy as JAX PPO."""

from __future__ import annotations

import math

import torch
from torch import nn


class ActorCritic(nn.Module):
    def __init__(self, observation_dim: int = 5, hidden_size: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(observation_dim, hidden_size), nn.Tanh(),
                                   nn.Linear(hidden_size, hidden_size), nn.Tanh())
        self.policy = nn.Linear(hidden_size, 2)
        self.value = nn.Linear(hidden_size, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        for layer in (self.trunk[0], self.trunk[2], self.value):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.kaiming_normal_(self.policy.weight, nonlinearity="relu")
        self.policy.weight.data *= 0.01
        nn.init.zeros_(self.policy.bias)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.trunk(observation.float())
        return self.policy(features), self.log_std.clamp(-5.0, 2.0), self.value(features).squeeze(-1)

    def act(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, value = self(observation)
        raw = mean + log_std.exp() * torch.randn_like(mean)
        return raw.tanh(), raw, gaussian_log_prob(raw, mean, log_std), value


def gaussian_log_prob(raw: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    z = (raw - mean) / log_std.exp()
    return (-0.5 * z.square() - log_std - 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)


def generalized_advantage(
    rewards: torch.Tensor, terminated: torch.Tensor, done: torch.Tensor,
    values: torch.Tensor, next_values: torch.Tensor, gamma: float, gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bootstrap time limits from their terminal observation; stop across resets."""
    advantage = torch.zeros_like(rewards[0])
    advantages = torch.empty_like(rewards)
    for t in range(rewards.shape[0] - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]) - values[t]
        advantage = delta + gamma * gae_lambda * (~done[t]) * advantage
        advantages[t] = advantage
    return advantages, advantages + values


def ppo_update(
    model: ActorCritic, optimizer: torch.optim.Optimizer, trajectory: dict[str, torch.Tensor],
    *, epochs: int, minibatch_size: int, gamma: float, gae_lambda: float,
    clip_epsilon: float, value_coefficient: float, entropy_coefficient: float,
) -> dict[str, float]:
    rewards = trajectory["rewards"]
    advantages, returns = generalized_advantage(
        rewards, trajectory["terminated"], trajectory["done"], trajectory["values"],
        trajectory["next_values"], gamma, gae_lambda)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    total = rewards.numel()
    if total % minibatch_size:
        raise ValueError("rollout_steps * num_envs must be divisible by minibatch_size")
    obs = trajectory["obs"].reshape(total, -1)
    raw = trajectory["raw"].reshape(total, 2)
    old_logp = trajectory["logp"].reshape(total)
    advantage = advantages.reshape(total)
    target = returns.reshape(total)
    last_losses = None
    for _ in range(epochs):
        for indices in torch.randperm(total, device=obs.device).split(minibatch_size):
            mean, log_std, value = model(obs[indices])
            logp = gaussian_log_prob(raw[indices], mean, log_std)
            ratio = (logp - old_logp[indices]).exp()
            actor = -torch.minimum(ratio * advantage[indices],
                ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantage[indices]).mean()
            critic = 0.5 * (value - target[indices]).square().mean()
            entropy = (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum()
            loss = actor + value_coefficient * critic - entropy_coefficient * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_losses = (loss.detach(), actor.detach(), critic.detach(), entropy.detach())
    return dict(zip(("loss", "actor_loss", "critic_loss", "entropy"),
                    (float(x) for x in last_losses)))
