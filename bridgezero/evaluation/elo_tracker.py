"""Elo rating tracking across training.

Maintains Elo ratings for agents in a population using the standard Elo
formula with K-factor decay.  Thread-safe for concurrent updates.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_RATING = 1500.0
DEFAULT_K = 32.0
MIN_K = 8.0
K_DECAY_GAMES = 100  # K halves every K_DECAY_GAMES games for an agent


# ---------------------------------------------------------------------------
# EloTracker
# ---------------------------------------------------------------------------

@dataclass
class EloTracker:
    """Maintains Elo ratings for agents in a population.

    Each agent starts at ``initial_rating`` (default 1500).  After each
    match (win, loss, or draw), both participants' ratings are updated
    using the standard Elo formula.

    The K-factor decays with the number of games an agent has played so
    that ratings stabilise over time.

    Attributes:
        initial_rating: Starting Elo for new agents.
        base_k: Base K-factor before decay.
    """

    initial_rating: float = DEFAULT_RATING
    base_k: float = DEFAULT_K

    # Internal storage
    _ratings: dict[int, float] = field(default_factory=dict)
    _games_played: dict[int, int] = field(default_factory=dict)
    _history: list[tuple[int, int, float]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def register(self, agent_id: int, rating: float | None = None) -> None:
        """Add an agent with an optional starting rating."""
        with self._lock:
            self._ratings[agent_id] = rating if rating is not None else self.initial_rating
            self._games_played.setdefault(agent_id, 0)

    def update(self, winner_id: int, loser_id: int, drawn: bool = False) -> None:
        """Update ratings after a match result.

        Args:
            winner_id: Agent who won (ignored if drawn).
            loser_id:  Agent who lost (ignored if drawn).
            drawn:     If True, the match is treated as a draw.
        """
        with self._lock:
            # Auto-register unknown agents
            for aid in (winner_id, loser_id):
                if aid not in self._ratings:
                    self._ratings[aid] = self.initial_rating
                    self._games_played[aid] = 0

            ra = self._ratings[winner_id]
            rb = self._ratings[loser_id]

            ea = self._expected(ra, rb)
            eb = 1.0 - ea

            if drawn:
                sa, sb = 0.5, 0.5
            else:
                sa, sb = 1.0, 0.0

            ka = self._k_factor(winner_id)
            kb = self._k_factor(loser_id)

            self._ratings[winner_id] = ra + ka * (sa - ea)
            self._ratings[loser_id] = rb + kb * (sb - eb)

            self._games_played[winner_id] = self._games_played.get(winner_id, 0) + 1
            self._games_played[loser_id] = self._games_played.get(loser_id, 0) + 1

            # Record for history / analysis
            self._history.append((winner_id, loser_id, 0.5 if drawn else 1.0))

    def get_rating(self, agent_id: int) -> float:
        """Return the current Elo rating for *agent_id*."""
        with self._lock:
            return self._ratings.get(agent_id, self.initial_rating)

    def get_rankings(self) -> list[tuple[int, float]]:
        """Return ``[(agent_id, rating)]`` sorted by rating descending."""
        with self._lock:
            items = list(self._ratings.items())
        items.sort(key=lambda x: x[1], reverse=True)
        return items

    def get_games_played(self, agent_id: int) -> int:
        """Number of games this agent has participated in."""
        with self._lock:
            return self._games_played.get(agent_id, 0)

    def reset(self) -> None:
        """Reset all ratings and history."""
        with self._lock:
            self._ratings.clear()
            self._games_played.clear()
            self._history.clear()

    def remove_agent(self, agent_id: int) -> None:
        """Remove an agent from the tracker."""
        with self._lock:
            self._ratings.pop(agent_id, None)
            self._games_played.pop(agent_id, None)

    # -----------------------------------------------------------------
    # Display
    # -----------------------------------------------------------------

    def summary(self) -> str:
        """Return a formatted rankings table."""
        rankings = self.get_rankings()
        if not rankings:
            return "No agents registered."
        lines = [
            f"{'Rank':<6}{'Agent':<10}{'Elo':<10}{'Games':<8}",
            "-" * 34,
        ]
        for rank, (aid, elo) in enumerate(rankings, 1):
            games = self.get_games_played(aid)
            lines.append(f"{rank:<6}{aid:<10}{elo:<10.1f}{games:<8}")
        return "\n".join(lines)

    # -----------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _expected(rating_a: float, rating_b: float) -> float:
        """Expected score for player A against player B."""
        return 1.0 / (1.0 + math.pow(10.0, (rating_b - rating_a) / 400.0))

    def _k_factor(self, agent_id: int) -> float:
        """Decaying K-factor based on games played."""
        games = self._games_played.get(agent_id, 0)
        decay = 0.5 ** (games / K_DECAY_GAMES)
        return max(self.base_k * decay, MIN_K)
