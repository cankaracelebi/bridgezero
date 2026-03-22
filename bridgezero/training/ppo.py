"""Proximal Policy Optimization for bridge bidding and card play."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.training.buffer import RolloutBuffer


# ---------------------------------------------------------------------------
# Protocol: any network the PPO trainer can update must expose these methods
# ---------------------------------------------------------------------------

class ActorCriticNetwork(Protocol):
    """Minimal interface for a network usable by the PPO trainer."""

    def forward_policy(self, obs: torch.Tensor) -> torch.Tensor:
        """Return logits over the action space (batch, num_actions)."""
        ...

    def forward_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return scalar value estimates (batch, 1) or (batch,)."""
        ...

    def parameters(self) -> ...:
        ...


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    clip_ratio: float = 0.2
    entropy_coeff: float = 0.001
    value_coeff: float = 1.0
    max_grad_norm: float = 0.5
    epochs_per_step: int = 10
    learning_rate: float = 1e-6
    adam_eps: float = 1e-5
    value_clip: float = 0.2  # clip value loss delta too


class PPO:
    """PPO trainer for updating policy and value networks.

    Implements the clipped surrogate objective with:
      - Clipped policy loss (ratio clamped to [1 - clip, 1 + clip])
      - Clipped value loss (optional, via value_clip)
      - Entropy bonus for exploration
      - Gradient norm clipping

    Usage::

        ppo = PPO(config, device="cuda")
        metrics = ppo.update(buffer, network)
    """

    def __init__(
        self,
        config: PPOConfig | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = config or PPOConfig()
        self.device = torch.device(device)
        self._optimizer: torch.optim.Optimizer | None = None

    # -----------------------------------------------------------------
    # Ensure optimiser exists (lazy creation so network can vary)
    # -----------------------------------------------------------------

    def _get_optimizer(self, network: nn.Module) -> torch.optim.Optimizer:
        if self._optimizer is None:
            self._optimizer = torch.optim.Adam(
                network.parameters(),
                lr=self.cfg.learning_rate,
                eps=self.cfg.adam_eps,
            )
        return self._optimizer

    def set_learning_rate(self, lr: float) -> None:
        """Dynamically adjust the learning rate (e.g. after spike)."""
        if self._optimizer is not None:
            for pg in self._optimizer.param_groups:
                pg["lr"] = lr
        self.cfg.learning_rate = lr

    # -----------------------------------------------------------------
    # Single-epoch forward/backward
    # -----------------------------------------------------------------

    @staticmethod
    def _policy_entropy(logits: torch.Tensor) -> torch.Tensor:
        """Compute per-sample entropy of the categorical policy."""
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        return -(probs * log_probs).sum(dim=-1)

    def _compute_losses(
        self,
        network: nn.Module,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the combined PPO loss for one minibatch.

        Returns (loss, metrics_dict).
        """
        obs = batch["obs"].to(self.device)
        actions = batch["actions"].to(self.device)
        old_log_probs = batch["old_log_probs"].to(self.device)
        old_values = batch["old_values"].to(self.device)
        returns = batch["returns"].to(self.device)
        advantages = batch["advantages"].to(self.device)

        # Normalise advantages (per minibatch)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # --- Forward pass ---
        logits = network.forward_policy(obs)  # (B, A)
        values = network.forward_value(obs).squeeze(-1)  # (B,)

        # New log probs under current policy
        log_probs_all = F.log_softmax(logits, dim=-1)  # (B, A)
        new_log_probs = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)  # (B,)

        # --- Policy (clipped surrogate) loss ---
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_ratio, 1.0 + self.cfg.clip_ratio) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # --- Value loss (optionally clipped) ---
        if self.cfg.value_clip > 0:
            value_pred_clipped = old_values + torch.clamp(
                values - old_values,
                -self.cfg.value_clip,
                self.cfg.value_clip,
            )
            vf_loss1 = F.mse_loss(values, returns)
            vf_loss2 = F.mse_loss(value_pred_clipped, returns)
            value_loss = torch.max(vf_loss1, vf_loss2)
        else:
            value_loss = F.mse_loss(values, returns)

        # --- Entropy bonus ---
        entropy = self._policy_entropy(logits).mean()

        # --- Combined ---
        loss = (
            policy_loss
            + self.cfg.value_coeff * value_loss
            - self.cfg.entropy_coeff * entropy
        )

        # Diagnostics
        with torch.no_grad():
            approx_kl = (old_log_probs - new_log_probs).mean().item()
            clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_ratio).float().mean().item()

        metrics = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "total_loss": loss.item(),
            "approx_kl": approx_kl,
            "clip_fraction": clip_frac,
            "mean_ratio": ratio.mean().item(),
        }

        return loss, metrics

    # -----------------------------------------------------------------
    # Full PPO update over the buffer
    # -----------------------------------------------------------------

    def update(
        self,
        buffer: RolloutBuffer,
        network: nn.Module,
        batch_size: int = 256,
    ) -> dict[str, float]:
        """Run multiple epochs of PPO over the filled buffer.

        Args:
            buffer: a ``RolloutBuffer`` with returns/advantages already
                computed.
            network: an ``ActorCriticNetwork`` (nn.Module) with
                ``forward_policy`` and ``forward_value``.
            batch_size: minibatch size for gradient steps.

        Returns:
            Dictionary of aggregated training metrics.
        """
        assert buffer.returns is not None, (
            "compute_returns_and_advantages must be called before update"
        )

        network.to(self.device)
        network.train()
        optimizer = self._get_optimizer(network)

        agg: dict[str, list[float]] = {}
        total_grad_norms: list[float] = []

        for _epoch in range(self.cfg.epochs_per_step):
            for batch in buffer.get_batches(batch_size):
                loss, metrics = self._compute_losses(network, batch)

                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    network.parameters(), self.cfg.max_grad_norm
                ).item()
                total_grad_norms.append(grad_norm)

                optimizer.step()

                for k, v in metrics.items():
                    agg.setdefault(k, []).append(v)

        # Aggregate metrics
        result: dict[str, float] = {k: sum(v) / len(v) for k, v in agg.items()}
        result["mean_grad_norm"] = sum(total_grad_norms) / max(len(total_grad_norms), 1)
        result["max_grad_norm"] = max(total_grad_norms) if total_grad_norms else 0.0
        result["num_updates"] = float(len(total_grad_norms))
        return result
