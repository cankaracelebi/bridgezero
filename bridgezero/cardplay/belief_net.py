"""Belief network: predicts hidden card locations from visible information."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from bridgezero.engine.types import Card, Direction, Hand, Suit, Rank, Strain, NUM_CALLS
from bridgezero.engine.trick import PlayState
from bridgezero.engine.auction import Auction


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BeliefNetConfig:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    max_play_seq_len: int = 52   # max cards played
    auction_summary_dim: int = 162  # from encode_auction_flat
    # Input sizes
    visible_cards_dim: int = 52
    contract_dim: int = 12  # level 7 one-hot + strain 5 one-hot
    # Output: P(card_i in hand_j) for 26 hidden cards x 2 hidden hands
    num_hidden_cards: int = 26   # at the start; decreases during play
    num_hidden_hands: int = 2    # LHO and RHO from declarer's perspective


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 200) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        return x + self.pe[:, : x.size(1)]


# ---------------------------------------------------------------------------
# Belief Network
# ---------------------------------------------------------------------------

class BeliefNetwork(nn.Module):
    """Predicts probability distribution of hidden card locations.

    Architecture: 4-layer Transformer encoder operating on a sequence
    of card-play events.  A global context token aggregates visible
    information (own hand, dummy, auction summary, contract) and the
    output is projected to per-card per-hand probabilities.

    Input features per play-step token:
        - Card played (52-dim one-hot)
        - Who played it (4-dim one-hot)
        - Trick number (scalar, normalised)
        - Position in trick (4-dim one-hot: 1st, 2nd, 3rd, 4th)
        Total: 63 dims

    Plus a ``[CLS]``-like global context token with:
        - Visible cards (52)
        - Auction summary (162)
        - Contract (12)
        Total: 226 dims

    Output:
        For each of up to 26 hidden cards, P(card in LHO) and
        P(card in RHO).  Shape: (batch, 52, 2).  For visible cards the
        output is ignored; the caller should mask.

    Loss: Binary cross-entropy per card per hand.
    """

    def __init__(self, config: BeliefNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or BeliefNetConfig()
        d = self.cfg.d_model

        # Token embedding for play-step features
        play_token_dim = 52 + 4 + 1 + 4  # card + player + trick_num + position_in_trick
        self.play_embed = nn.Linear(play_token_dim, d)

        # Context token embedding
        ctx_dim = self.cfg.visible_cards_dim + self.cfg.auction_summary_dim + self.cfg.contract_dim
        self.ctx_embed = nn.Linear(ctx_dim, d)

        # Positional encoding
        self.pos_enc = SinusoidalPE(d, max_len=self.cfg.max_play_seq_len + 1)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=d * 4,
            dropout=self.cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=self.cfg.n_layers
        )

        # Output head: from CLS token to (52, 2) logits
        self.output_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 52 * 2),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        visible_cards: torch.Tensor,
        play_sequence: torch.Tensor,
        auction_summary: torch.Tensor,
        contract_info: torch.Tensor,
        seq_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            visible_cards: (batch, 52) binary -- cards the viewer can see.
            play_sequence: (batch, seq_len, 61) -- per-step features.
            auction_summary: (batch, 162) -- flat auction encoding.
            contract_info: (batch, 12) -- one-hot level + strain.
            seq_mask: (batch, seq_len) boolean mask -- True for padded
                positions.

        Returns:
            (batch, 52, 2) -- probability that each card is in hand 0
            (LHO) or hand 1 (RHO).  Apply sigmoid externally or use
            BCEWithLogitsLoss.
        """
        B = visible_cards.size(0)
        device = visible_cards.device

        # Context token
        ctx_features = torch.cat([visible_cards, auction_summary, contract_info], dim=-1)
        ctx_token = self.ctx_embed(ctx_features).unsqueeze(1)  # (B, 1, d)

        # Play tokens
        seq_len = play_sequence.size(1)
        if seq_len > 0:
            play_tokens = self.play_embed(play_sequence)  # (B, S, d)
            tokens = torch.cat([ctx_token, play_tokens], dim=1)  # (B, 1+S, d)
        else:
            tokens = ctx_token  # (B, 1, d)

        # Add positional encoding
        tokens = self.pos_enc(tokens)

        # Build key_padding_mask if needed
        if seq_mask is not None and seq_len > 0:
            # Prepend False for the CLS token (never masked)
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
            full_mask = torch.cat([cls_mask, seq_mask], dim=1)
        else:
            full_mask = None

        # Transformer
        out = self.transformer(tokens, src_key_padding_mask=full_mask)

        # Use CLS token (position 0) for prediction
        cls_out = out[:, 0, :]  # (B, d)

        # Output: (B, 52*2) -> (B, 52, 2)
        logits = self.output_head(cls_out)
        return logits.view(B, 52, 2)

    # -----------------------------------------------------------------
    # Convenience: encode play state into tensors
    # -----------------------------------------------------------------

    @staticmethod
    def encode_play_sequence(
        play_state: PlayState,
    ) -> np.ndarray:
        """Encode the card-play history as a (num_cards_played, 61) array.

        Each row: card (52) + player (4) + trick_num (1) + position_in_trick (4).
        """
        rows: list[np.ndarray] = []
        for trick_idx, trick in enumerate(play_state.tricks):
            for pos_idx, (direction, card) in enumerate(trick.cards):
                row = np.zeros(61, dtype=np.float32)
                row[card.index] = 1.0                  # card one-hot
                row[52 + direction.value] = 1.0        # player one-hot
                row[56] = trick_idx / 13.0             # normalised trick number
                row[57 + pos_idx] = 1.0                # position in trick
                rows.append(row)

        if not rows:
            return np.zeros((0, 61), dtype=np.float32)
        return np.stack(rows)

    @staticmethod
    def encode_contract(play_state: PlayState) -> np.ndarray:
        """Encode contract as (12,) vector: level one-hot (7) + strain one-hot (5)."""
        v = np.zeros(12, dtype=np.float32)
        v[play_state.contract.level - 1] = 1.0
        v[7 + play_state.contract.strain.value] = 1.0
        return v

    @staticmethod
    def encode_visible_cards(
        play_state: PlayState,
        viewer: Direction,
    ) -> np.ndarray:
        """Return (52,) binary vector of cards currently visible to ``viewer``."""
        vis = np.zeros(52, dtype=np.float32)
        visible = play_state.visible_cards(viewer)
        for d, hand in visible.items():
            if hand is not None:
                for card in hand:
                    vis[card.index] = 1.0
        # Also mark played cards as visible
        for card in play_state.cards_played():
            vis[card.index] = 1.0
        return vis


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def belief_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    hidden_mask: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy loss, masked to hidden cards only.

    Args:
        logits: (B, 52, 2) raw logits from BeliefNetwork.
        targets: (B, 52, 2) binary targets -- 1 if card is in that hand.
        hidden_mask: (B, 52) boolean mask -- True for hidden cards.

    Returns:
        Scalar loss averaged over hidden cards.
    """
    # Flatten card and hand dims
    logits_flat = logits.view(-1, 2)      # (B*52, 2)
    targets_flat = targets.view(-1, 2)    # (B*52, 2)
    mask_flat = hidden_mask.view(-1)      # (B*52,)

    bce = F.binary_cross_entropy_with_logits(
        logits_flat, targets_flat, reduction="none"
    )  # (B*52, 2)

    # Mean over hand dim, then mask
    bce_per_card = bce.mean(dim=-1)  # (B*52,)
    masked = bce_per_card * mask_flat.float()

    num_hidden = mask_flat.float().sum().clamp(min=1.0)
    return masked.sum() / num_hidden
