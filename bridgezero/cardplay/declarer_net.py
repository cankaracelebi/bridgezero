"""Declarer play network -- sees own hand (13) + dummy (13) = 26 known cards.

Architecture: MLP with residual connections.
  Linear(obs_dim -> 1024) -> ReLU
  -> [Residual(Linear(1024 -> 1024) -> ReLU)] x 3
  -> Policy head: Linear(1024 -> 52)   (logits, masked to legal cards)
  -> Value head:  Linear(1024 -> 1)    (expected tricks for declarer, 0-13)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.engine.state import PLAY_OBS_DIM


class ResidualBlock(nn.Module):
    """Pre-activation residual block: LayerNorm -> ReLU -> Linear -> LayerNorm -> ReLU -> Linear."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.ln1(x)
        out = F.relu(out)
        out = self.fc1(out)
        out = self.ln2(out)
        out = F.relu(out)
        out = self.fc2(out)
        return residual + out


class DeclarerNetwork(nn.Module):
    """Declarer card play policy + value network.

    Parameters
    ----------
    obs_dim : int
        Dimension of the play observation vector (default 752 from state.py).
    hidden_dim : int
        Width of hidden layers (default 1024).
    num_residual_blocks : int
        Number of residual blocks (default 3).
    """

    def __init__(
        self,
        obs_dim: int = PLAY_OBS_DIM,
        hidden_dim: int = 1024,
        num_residual_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(obs_dim, hidden_dim)

        # Residual tower
        self.residual_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for _ in range(num_residual_blocks)]
        )

        # Shared layer norm before heads
        self.ln_out = nn.LayerNorm(hidden_dim)

        # Policy head: logits over 52 cards
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 52),
        )

        # Value head: scalar value estimate (expected declarer tricks / 13)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal initialization for better gradient flow."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=2**0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Policy head final layer: small init for near-uniform initial policy
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        # Value head final layer: small init for near-zero initial value
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        obs : Tensor [batch, obs_dim]
            Play observation vector.
        legal_mask : Tensor [batch, 52], optional
            Boolean mask of legal cards.  Illegal positions are set to -inf
            in the logits.  If None, all 52 positions are kept.

        Returns
        -------
        dict with keys:
            logits : Tensor [batch, 52]   -- raw logits (after masking)
            policy : Tensor [batch, 52]   -- softmax probabilities
            value  : Tensor [batch, 1]    -- estimated tricks / 13 (sigmoid output)
        """
        # Trunk
        h = F.relu(self.input_proj(obs))
        for block in self.residual_blocks:
            h = block(h)
        h = self.ln_out(h)

        # Policy
        logits = self.policy_head(h)
        if legal_mask is not None:
            # Mask out illegal cards with large negative value
            logits = logits.masked_fill(~legal_mask, -1e9)
        policy = F.softmax(logits, dim=-1)

        # Value: sigmoid to keep in [0, 1] range (representing tricks/13)
        value = torch.sigmoid(self.value_head(h))

        return {
            "logits": logits,
            "policy": policy,
            "value": value,
        }

    def select_card(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select a card to play.

        Parameters
        ----------
        obs : Tensor [batch, obs_dim]
        legal_mask : Tensor [batch, 52]
        greedy : bool
            If True, pick the highest-probability legal card.
        temperature : float
            Temperature for sampling (ignored if greedy).

        Returns
        -------
        card_idx : Tensor [batch]  -- selected card index (0-51)
        log_prob : Tensor [batch]  -- log probability of the selected card
        """
        out = self.forward(obs, legal_mask)
        logits = out["logits"]

        if greedy:
            card_idx = logits.argmax(dim=-1)
        else:
            scaled_logits = logits / max(temperature, 1e-8)
            # Re-mask after temperature scaling
            if legal_mask is not None:
                scaled_logits = scaled_logits.masked_fill(~legal_mask, -1e9)
            probs = F.softmax(scaled_logits, dim=-1)
            card_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)

        log_prob = F.log_softmax(logits, dim=-1)
        selected_log_prob = log_prob.gather(1, card_idx.unsqueeze(-1)).squeeze(-1)

        return card_idx, selected_log_prob
