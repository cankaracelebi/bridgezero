"""Track opponent tendencies across multiple deals.

Uses a small LSTM to encode the history of an opponent's bids and plays
across consecutive deals, producing an embedding that captures their
style and tendencies.  This embedding can bias the belief updater or
be used as extra context for the bidding/play networks.

When the LSTM is not trained (no checkpoint), falls back to a
statistics-based model that tracks simple frequency counts.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from bridgezero.engine.types import (
    Call,
    Card,
    Direction,
    Suit,
    Strain,
    NUM_CALLS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Statistical opponent model (no neural network needed)
# ---------------------------------------------------------------------------

@dataclass
class OpponentStats:
    """Frequency-based statistics for one opponent direction.

    Tracks:
      - Bid frequency histogram
      - Suit preference (which suits they tend to bid/lead)
      - Aggressiveness (how often they overbid)
      - Passivity (how often they pass with opening strength)
    """
    bid_counts: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    suit_leads: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    total_bids: int = 0
    total_leads: int = 0
    total_deals: int = 0
    total_aggressive: int = 0  # bids at higher level than needed
    total_passive: int = 0  # passes when could have bid

    @property
    def aggressiveness(self) -> float:
        """Fraction of bids that were aggressive (overbids)."""
        if self.total_bids == 0:
            return 0.5
        return self.total_aggressive / self.total_bids

    @property
    def passivity(self) -> float:
        """Fraction of opportunities where opponent passed."""
        if self.total_deals == 0:
            return 0.5
        return self.total_passive / max(self.total_deals, 1)

    def bid_distribution(self) -> np.ndarray:
        """Normalised distribution over the 38 call indices."""
        dist = np.zeros(NUM_CALLS, dtype=np.float64)
        for bid_idx, count in self.bid_counts.items():
            if 0 <= bid_idx < NUM_CALLS:
                dist[bid_idx] = count
        total = dist.sum()
        if total > 0:
            dist /= total
        else:
            dist[:] = 1.0 / NUM_CALLS
        return dist

    def suit_lead_distribution(self) -> np.ndarray:
        """Normalised distribution over 4 suits for opening leads."""
        dist = np.zeros(4, dtype=np.float64)
        for suit_idx, count in self.suit_leads.items():
            if 0 <= suit_idx < 4:
                dist[suit_idx] = count
        total = dist.sum()
        if total > 0:
            dist /= total
        else:
            dist[:] = 0.25
        return dist

    def summary_vector(self) -> np.ndarray:
        """Compact summary: 48-dim vector for use as model input.

        Layout:
          38 dims: bid distribution
           4 dims: suit lead distribution
           1 dim:  aggressiveness
           1 dim:  passivity
           4 dims: reserved
        """
        bid_dist = self.bid_distribution()
        lead_dist = self.suit_lead_distribution()
        extra = np.array([
            self.aggressiveness,
            self.passivity,
            min(self.total_deals / 100.0, 1.0),  # experience factor
            0.0,  # reserved
        ], dtype=np.float64)
        return np.concatenate([bid_dist, lead_dist, extra])


# ---------------------------------------------------------------------------
# Neural opponent model (LSTM)
# ---------------------------------------------------------------------------

OPPONENT_EMBED_DIM = 64
OPPONENT_ACTION_DIM = NUM_CALLS + 52  # 38 bid actions + 52 card actions = 90
MAX_HISTORY_LEN = 200  # max actions to remember per opponent


class OpponentLSTM(nn.Module if HAS_TORCH else object):
    """Small LSTM that encodes an opponent's action history.

    Input: sequence of (action_embedding) tokens from past deals.
    Output: a fixed-size embedding vector capturing the opponent's style.
    """

    def __init__(
        self,
        action_dim: int = OPPONENT_ACTION_DIM,
        embed_dim: int = 32,
        hidden_dim: int = OPPONENT_EMBED_DIM,
        num_layers: int = 1,
    ) -> None:
        if not HAS_TORCH:
            return
        super().__init__()
        self.action_embed = nn.Embedding(action_dim + 1, embed_dim, padding_idx=action_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.hidden_dim = hidden_dim

    def forward(self, action_ids: 'torch.Tensor') -> 'torch.Tensor':
        """Encode a sequence of action ids.

        Args:
            action_ids: LongTensor of shape (batch, seq_len).

        Returns:
            Tensor of shape (batch, hidden_dim) -- the opponent embedding.
        """
        embedded = self.action_embed(action_ids)  # (B, L, embed_dim)
        _, (h_n, _) = self.lstm(embedded)  # h_n: (layers, B, hidden_dim)
        return h_n[-1]  # (B, hidden_dim)


# ---------------------------------------------------------------------------
# OpponentModel
# ---------------------------------------------------------------------------

class OpponentModel:
    """Track opponent tendencies across multiple deals.

    Maintains statistics and, optionally, a learned LSTM embedding for
    each opponent (identified by Direction).

    Usage::

        model = OpponentModel()

        # After each deal:
        model.record_bids(Direction.EAST, bid_indices)
        model.record_lead(Direction.EAST, lead_card)

        # Query:
        stats = model.get_stats(Direction.EAST)
        embedding = model.get_embedding(Direction.EAST)
    """

    def __init__(
        self,
        use_neural: bool = False,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        self._stats: dict[Direction, OpponentStats] = {d: OpponentStats() for d in Direction}
        self._action_history: dict[Direction, list[int]] = {d: [] for d in Direction}
        self._neural: Optional[OpponentLSTM] = None

        if use_neural and HAS_TORCH:
            self._neural = OpponentLSTM()
            if checkpoint_path is not None:
                try:
                    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    self._neural.load_state_dict(state_dict)
                    self._neural.eval()
                    logger.info("Loaded opponent model from %s", checkpoint_path)
                except Exception as e:
                    logger.warning("Failed to load opponent model: %s", e)
                    self._neural = None

    # -----------------------------------------------------------------
    # Recording observations
    # -----------------------------------------------------------------

    def record_bids(
        self,
        direction: Direction,
        bid_indices: Sequence[int],
    ) -> None:
        """Record bids made by an opponent in one deal."""
        stats = self._stats[direction]
        for idx in bid_indices:
            stats.bid_counts[idx] += 1
            stats.total_bids += 1
            # Track in action history for LSTM
            self._action_history[direction].append(idx)
        stats.total_deals += 1

        # Keep history bounded
        if len(self._action_history[direction]) > MAX_HISTORY_LEN:
            self._action_history[direction] = self._action_history[direction][-MAX_HISTORY_LEN:]

    def record_lead(self, direction: Direction, card: Card) -> None:
        """Record an opening lead by an opponent."""
        stats = self._stats[direction]
        stats.suit_leads[card.suit.value] += 1
        stats.total_leads += 1
        # Card index offset by NUM_CALLS for LSTM
        self._action_history[direction].append(NUM_CALLS + card.index)

    def record_card_play(self, direction: Direction, card: Card) -> None:
        """Record a card play (not opening lead)."""
        self._action_history[direction].append(NUM_CALLS + card.index)
        if len(self._action_history[direction]) > MAX_HISTORY_LEN:
            self._action_history[direction] = self._action_history[direction][-MAX_HISTORY_LEN:]

    def record_aggressive(self, direction: Direction) -> None:
        """Mark that the opponent made an aggressive bid."""
        self._stats[direction].total_aggressive += 1

    def record_passive(self, direction: Direction) -> None:
        """Mark that the opponent passed when they could have bid."""
        self._stats[direction].total_passive += 1

    # -----------------------------------------------------------------
    # Querying
    # -----------------------------------------------------------------

    def get_stats(self, direction: Direction) -> OpponentStats:
        """Get the statistics tracker for an opponent."""
        return self._stats[direction]

    def get_embedding(self, direction: Direction) -> np.ndarray:
        """Get the opponent embedding vector.

        If the neural model is available, returns the LSTM output.
        Otherwise, returns the statistical summary vector.
        """
        if self._neural is not None and HAS_TORCH:
            history = self._action_history[direction]
            if not history:
                return np.zeros(OPPONENT_EMBED_DIM, dtype=np.float32)

            # Prepare input
            ids = torch.tensor([history[-MAX_HISTORY_LEN:]], dtype=torch.long)
            with torch.no_grad():
                embed = self._neural(ids)  # (1, hidden_dim)
            return embed.squeeze(0).numpy()

        # Fallback: statistical summary
        stats = self._stats[direction]
        vec = stats.summary_vector()
        # Pad or truncate to OPPONENT_EMBED_DIM
        result = np.zeros(OPPONENT_EMBED_DIM, dtype=np.float64)
        n = min(len(vec), OPPONENT_EMBED_DIM)
        result[:n] = vec[:n]
        return result

    def get_all_embeddings(self) -> dict[Direction, np.ndarray]:
        """Get embeddings for all four directions."""
        return {d: self.get_embedding(d) for d in Direction}

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def reset_direction(self, direction: Direction) -> None:
        """Reset stats for one direction (e.g. when opponents change)."""
        self._stats[direction] = OpponentStats()
        self._action_history[direction] = []

    def reset_all(self) -> None:
        """Reset all opponent stats."""
        for d in Direction:
            self.reset_direction(d)

    def summary(self) -> str:
        """Print a summary of all opponent stats."""
        lines = ["Opponent Model Summary:"]
        for d in Direction:
            stats = self._stats[d]
            if stats.total_deals > 0:
                lines.append(
                    f"  {d.name}: {stats.total_deals} deals, "
                    f"{stats.total_bids} bids, "
                    f"aggr={stats.aggressiveness:.2f}, "
                    f"pass={stats.passivity:.2f}"
                )
        return "\n".join(lines)
