"""Defense play network -- sees own hand (13) + dummy (13), partner's hand hidden.

Same architecture as DeclarerNetwork but with separate weights.
Defense has less information (cannot see partner's cards) and different
strategic objectives (trying to set the contract rather than make it).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.engine.state import PLAY_OBS_DIM
from bridgezero.cardplay.declarer_net import ResidualBlock


class DefenseNetwork(nn.Module):
    """Defender card play policy + value network.

    Same architecture as DeclarerNetwork (MLP with residual blocks) but
    with separate weights.  The defender's observation encodes what they
    can see: own 13 cards + dummy's remaining cards + play history.
    Partner's hand is hidden.

    Parameters
    ----------
    obs_dim : int
        Dimension of the play observation vector (default 752).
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

        # Value head: scalar value for defense (expected defensive tricks / 13)
        # Note: this is from the defender's perspective, so higher is better
        # for the defending side.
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
        # Value head final layer: small init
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
            Play observation vector (from defender's perspective).
        legal_mask : Tensor [batch, 52], optional
            Boolean mask of legal cards.

        Returns
        -------
        dict with keys:
            logits : Tensor [batch, 52]   -- raw logits (masked)
            policy : Tensor [batch, 52]   -- softmax probabilities
            value  : Tensor [batch, 1]    -- estimated defense tricks / 13
        """
        h = F.relu(self.input_proj(obs))
        for block in self.residual_blocks:
            h = block(h)
        h = self.ln_out(h)

        # Policy
        logits = self.policy_head(h)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)
        policy = F.softmax(logits, dim=-1)

        # Value: sigmoid to [0, 1] range (defense tricks / 13)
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
            if legal_mask is not None:
                scaled_logits = scaled_logits.masked_fill(~legal_mask, -1e9)
            probs = F.softmax(scaled_logits, dim=-1)
            card_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)

        log_prob = F.log_softmax(logits, dim=-1)
        selected_log_prob = log_prob.gather(1, card_idx.unsqueeze(-1)).squeeze(-1)

        return card_idx, selected_log_prob
