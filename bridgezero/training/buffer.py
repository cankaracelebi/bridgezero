"""Experience replay buffer for PPO training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generator

import torch
import numpy as np


@dataclass(slots=True)
class RolloutBuffer:
    """Stores trajectories from self-play for PPO updates.

    Stores per timestep:
        obs, action, log_prob, value, reward, done

    After an episode completes, call ``compute_returns_and_advantages``
    to fill in the return and advantage tensors using GAE.  Then iterate
    over randomised minibatches via ``get_batches``.
    """

    obs: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)

    # Populated by compute_returns_and_advantages
    returns: torch.Tensor | None = field(default=None, init=False, repr=False)
    advantages: torch.Tensor | None = field(default=None, init=False, repr=False)

    # Pre-built tensors (populated lazily in _build_tensors)
    _obs_tensor: torch.Tensor | None = field(default=None, init=False, repr=False)
    _action_tensor: torch.Tensor | None = field(default=None, init=False, repr=False)
    _old_log_prob_tensor: torch.Tensor | None = field(default=None, init=False, repr=False)
    _old_value_tensor: torch.Tensor | None = field(default=None, init=False, repr=False)

    # -----------------------------------------------------------------
    # Collect transitions
    # -----------------------------------------------------------------

    def add(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """Append a single transition to the buffer."""
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def add_batch(
        self,
        obs_batch: list[np.ndarray],
        action_batch: list[int],
        log_prob_batch: list[float],
        value_batch: list[float],
        reward_batch: list[float],
        done_batch: list[bool],
    ) -> None:
        """Append a batch of transitions."""
        self.obs.extend(obs_batch)
        self.actions.extend(action_batch)
        self.log_probs.extend(log_prob_batch)
        self.values.extend(value_batch)
        self.rewards.extend(reward_batch)
        self.dones.extend(done_batch)

    # -----------------------------------------------------------------
    # GAE advantage computation
    # -----------------------------------------------------------------

    def compute_returns_and_advantages(
        self,
        last_value: float = 0.0,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute generalised advantage estimates and discounted returns.

        Bridge is an episodic game with gamma=1.0 by default (no
        discounting within an episode).  GAE lambda controls the
        bias-variance trade-off of the advantage estimator.

        Args:
            last_value: Bootstrap value for the last state if the episode
                was truncated (0.0 for terminal states).
            gamma: Discount factor.  1.0 for bridge (finite horizon).
            gae_lambda: GAE smoothing parameter.
        """
        n = len(self.rewards)
        if n == 0:
            self.returns = torch.zeros(0)
            self.advantages = torch.zeros(0)
            return

        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t + 1]

            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        self.advantages = torch.from_numpy(advantages)
        self.returns = self.advantages + torch.from_numpy(values)

    # -----------------------------------------------------------------
    # Minibatch iteration
    # -----------------------------------------------------------------

    def _build_tensors(self) -> None:
        """Convert list storage to tensors (once, lazily)."""
        if self._obs_tensor is not None:
            return
        self._obs_tensor = torch.from_numpy(np.stack(self.obs))
        self._action_tensor = torch.tensor(self.actions, dtype=torch.long)
        self._old_log_prob_tensor = torch.tensor(self.log_probs, dtype=torch.float32)
        self._old_value_tensor = torch.tensor(self.values, dtype=torch.float32)

    def get_batches(
        self,
        batch_size: int,
    ) -> Generator[dict[str, torch.Tensor], None, None]:
        """Yield randomised minibatches for PPO updates.

        Each yielded dict contains keys:
            obs, actions, old_log_probs, old_values, returns, advantages

        All tensors are on CPU; the caller should move them to the
        training device.
        """
        assert self.returns is not None and self.advantages is not None, (
            "Call compute_returns_and_advantages before get_batches"
        )
        self._build_tensors()

        n = len(self.rewards)
        indices = torch.randperm(n)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]

            yield {
                "obs": self._obs_tensor[idx],           # type: ignore[index]
                "actions": self._action_tensor[idx],     # type: ignore[index]
                "old_log_probs": self._old_log_prob_tensor[idx],  # type: ignore[index]
                "old_values": self._old_value_tensor[idx],  # type: ignore[index]
                "returns": self.returns[idx],
                "advantages": self.advantages[idx],
            }

    # -----------------------------------------------------------------
    # Housekeeping
    # -----------------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        """Remove all stored data so the buffer can be reused."""
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()
        self.returns = None
        self.advantages = None
        self._obs_tensor = None
        self._action_tensor = None
        self._old_log_prob_tensor = None
        self._old_value_tensor = None

    def __len__(self) -> int:
        return self.size
