"""Suphx-style oracle coaching: use hidden info during early training."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import numpy as np

from bridgezero.engine.types import Deal, Direction, Hand

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class OracleCoachConfig:
    """Controls the oracle dropout schedule.

    During ``warmup_steps`` the value network receives all 4 hands
    (oracle mode).  After that, the probability of oracle mode decays
    exponentially towards zero over ``decay_steps``.

    Schedule:
        p_oracle(step) = 1.0                          if step < warmup_steps
        p_oracle(step) = exp(-(step - warmup) / tau)  if step >= warmup_steps
    where tau = decay_steps / 5  (so p ~ 0.007 at end of decay window).
    """
    warmup_steps: int = 1000
    decay_steps: int = 4000
    min_oracle_prob: float = 0.0  # floor (0 = fully turn off)


# ---------------------------------------------------------------------------
# Oracle Coach
# ---------------------------------------------------------------------------

class OracleCoach:
    """Provides hidden information to the value network during early training.

    In bridge, the value of a position depends heavily on the unseen
    cards.  Training the value head from scratch with imperfect
    information is very noisy.  Following the Suphx approach, we let
    the value network see all 4 hands ("oracle mode") during the early
    stages of training, then gradually remove this crutch so that it
    learns to estimate value from visible information alone.

    Usage::

        coach = OracleCoach()

        # When constructing the value observation:
        obs = coach.make_value_obs(
            base_obs, deal, perspective, step,
            encode_hand_fn=lambda h: h.to_binary(),
        )
    """

    def __init__(self, config: OracleCoachConfig | None = None) -> None:
        self.cfg = config or OracleCoachConfig()
        self._rng = np.random.default_rng()
        self._tau = max(self.cfg.decay_steps / 5.0, 1.0)

    # -----------------------------------------------------------------
    # Oracle probability schedule
    # -----------------------------------------------------------------

    def oracle_prob(self, step: int) -> float:
        """Return the probability of using oracle mode at this step."""
        if step < self.cfg.warmup_steps:
            return 1.0
        elapsed = step - self.cfg.warmup_steps
        p = math.exp(-elapsed / self._tau)
        return max(p, self.cfg.min_oracle_prob)

    def use_oracle(self, step: int) -> bool:
        """Stochastically decide whether to use oracle mode this step."""
        return float(self._rng.random()) < self.oracle_prob(step)

    # -----------------------------------------------------------------
    # Observation construction
    # -----------------------------------------------------------------

    def make_value_obs(
        self,
        base_obs: np.ndarray,
        deal: Deal,
        perspective: Direction,
        step: int,
    ) -> np.ndarray:
        """Construct the value-network observation, optionally including
        hidden hands.

        When oracle mode is active, we append the binary encodings of
        the two hidden hands (2 x 52 = 104 extra dims).  When oracle
        mode is off, those 104 dims are set to zero so the network
        input shape stays constant.

        Args:
            base_obs: The normal observation vector (e.g., from
                ``encode_bidding_observation`` or
                ``encode_play_observation``).
            deal: The full deal (oracle has access to everything).
            perspective: The seat we are computing value for.
            step: Current training step.

        Returns:
            Observation vector of shape ``(len(base_obs) + 104,)``.
        """
        oracle_on = self.use_oracle(step)
        hidden_enc = self._encode_hidden_hands(deal, perspective, oracle_on)
        return np.concatenate([base_obs, hidden_enc])

    def make_value_obs_batch(
        self,
        base_obs_batch: np.ndarray,
        deals: list[Deal],
        perspectives: list[Direction],
        step: int,
    ) -> np.ndarray:
        """Batch version of ``make_value_obs``.

        One oracle-mode decision is made *per batch* (not per sample),
        consistent with the Suphx implementation where the entire
        batch uses the same mode.

        Args:
            base_obs_batch: shape (B, obs_dim).
            deals: list of B deals.
            perspectives: list of B directions.
            step: current training step.

        Returns:
            Array of shape (B, obs_dim + 104).
        """
        oracle_on = self.use_oracle(step)
        batch_size = base_obs_batch.shape[0]
        hidden_parts = np.zeros((batch_size, 104), dtype=np.float32)

        if oracle_on:
            for i, (deal, persp) in enumerate(zip(deals, perspectives)):
                hidden_parts[i] = self._encode_hidden_hands(deal, persp, oracle_on=True)

        return np.concatenate([base_obs_batch, hidden_parts], axis=1)

    # -----------------------------------------------------------------
    # Value head wrapper
    # -----------------------------------------------------------------

    def forward_value(
        self,
        value_head: nn.Module,
        obs: torch.Tensor,
        step: int,
        deal: Deal | None = None,
        perspective: Direction | None = None,
    ) -> torch.Tensor:
        """Forward pass through the value head with optional oracle info.

        If ``deal`` and ``perspective`` are provided and oracle mode is
        active, the hidden-hand features are concatenated.  Otherwise
        zeros are used.

        Args:
            value_head: the value network (expects full obs including
                the 104-dim oracle slot).
            obs: base observation tensor (B, obs_dim).
            step: training step.
            deal: optional deal for oracle encoding.
            perspective: optional viewer seat.

        Returns:
            Value estimate tensor (B, 1) or (B,).
        """
        B = obs.size(0)
        device = obs.device

        oracle_on = self.use_oracle(step) and deal is not None and perspective is not None

        if oracle_on:
            hidden_np = self._encode_hidden_hands(deal, perspective, oracle_on=True)
            hidden_t = torch.tensor(hidden_np, dtype=torch.float32, device=device)
            hidden_t = hidden_t.unsqueeze(0).expand(B, -1)
        else:
            hidden_t = torch.zeros(B, 104, dtype=torch.float32, device=device)

        full_obs = torch.cat([obs, hidden_t], dim=-1)
        return value_head(full_obs)

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _encode_hidden_hands(
        deal: Deal,
        perspective: Direction,
        oracle_on: bool,
    ) -> np.ndarray:
        """Return a (104,) vector with the two hidden hands encoded.

        Hidden hands are the ones *not* visible to ``perspective``:
        in bidding, only the own hand is visible, so 3 hands are hidden
        but we encode 2 (the opponents -- partner info is partially
        inferable from the auction).

        For simplicity we always encode LHO and RHO (the two opponents).
        """
        result = np.zeros(104, dtype=np.float32)
        if not oracle_on:
            return result

        lho = perspective.lho
        rho = perspective.rho

        lho_hand = deal.hands[lho]
        rho_hand = deal.hands[rho]

        lho_bin = np.array(lho_hand.to_binary(), dtype=np.float32)
        rho_bin = np.array(rho_hand.to_binary(), dtype=np.float32)

        result[:52] = lho_bin
        result[52:] = rho_bin
        return result

    # -----------------------------------------------------------------
    # Logging helpers
    # -----------------------------------------------------------------

    def summary(self, step: int) -> dict[str, float]:
        return {
            "oracle_prob": self.oracle_prob(step),
            "oracle_active": float(self.oracle_prob(step) > 0.01),
        }
