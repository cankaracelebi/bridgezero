"""Duplicate bridge evaluation: same deals, swap seats.

In duplicate bridge each deal is played twice -- once with Agent A as NS and
Agent B as EW, then reversed.  The IMP swing for a deal is computed from the
sum of both raw scores from NS perspective.  This cancels out deal-luck and
measures pure skill difference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

from bridgezero.engine.types import Deal, Direction, Pair
from bridgezero.engine.game import Game, GameResult
from bridgezero.engine.scoring import score_to_imps
from bridgezero.agents.base import Agent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class BoardResult:
    """Result of a single board (deal played from both sides)."""
    deal_index: int
    ns_a_result: GameResult  # Agent A sitting NS
    ns_b_result: GameResult  # Agent B sitting NS (A sits EW)

    @property
    def score_a_ns(self) -> int:
        """NS score when A is NS."""
        return self.ns_a_result.ns_score

    @property
    def score_b_ns(self) -> int:
        """NS score when B is NS (A is EW)."""
        return self.ns_b_result.ns_score

    @property
    def imp_swing_for_a(self) -> int:
        """IMP swing favouring Agent A.

        When A is NS:  A scores ``score_a_ns``.
        When A is EW:  A scores ``-score_b_ns`` (negative of NS score).
        Net difference = score_a_ns - score_b_ns  (positive favours A).
        """
        return score_to_imps(self.score_a_ns - self.score_b_ns)


@dataclass
class DuplicateResult:
    """Aggregate result of a duplicate match."""
    boards: list[BoardResult] = field(default_factory=list)

    @property
    def num_boards(self) -> int:
        return len(self.boards)

    @property
    def total_imps_a(self) -> int:
        """Total IMPs for Agent A."""
        return sum(b.imp_swing_for_a for b in self.boards)

    @property
    def total_imps_b(self) -> int:
        return -self.total_imps_a

    @property
    def imps_per_deal(self) -> float:
        """Average IMPs per deal for Agent A."""
        if not self.boards:
            return 0.0
        return self.total_imps_a / self.num_boards

    @property
    def wins_a(self) -> int:
        return sum(1 for b in self.boards if b.imp_swing_for_a > 0)

    @property
    def wins_b(self) -> int:
        return sum(1 for b in self.boards if b.imp_swing_for_a < 0)

    @property
    def draws(self) -> int:
        return sum(1 for b in self.boards if b.imp_swing_for_a == 0)

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Duplicate Match: {self.num_boards} boards",
            f"  Agent A total:  {self.total_imps_a:+d} IMPs",
            f"  Agent B total:  {self.total_imps_b:+d} IMPs",
            f"  IMPs/deal (A):  {self.imps_per_deal:+.2f}",
            f"  Wins A/B/Draw:  {self.wins_a} / {self.wins_b} / {self.draws}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# DuplicateMatch runner
# ---------------------------------------------------------------------------

class DuplicateMatch:
    """Run duplicate bridge: play each deal from both sides.

    For each deal:
      1. Agent A = NS, Agent B = EW  ->  score_1 (NS perspective)
      2. Agent B = NS, Agent A = EW  ->  score_2 (NS perspective)
      IMP swing for A = score_to_imps(score_1 - score_2)

    Usage::

        match = DuplicateMatch()
        result = match.run(deals, agent_a, agent_b)
        print(result.summary())
    """

    def run(
        self,
        deals: Sequence[Deal],
        agent_a: Agent,
        agent_b: Agent,
    ) -> DuplicateResult:
        """Play all deals in duplicate and return the aggregate result.

        Args:
            deals:   Sequence of Deal objects.
            agent_a: First agent (positive IMPs = A wins).
            agent_b: Second agent.

        Returns:
            DuplicateResult with per-board and aggregate statistics.
        """
        result = DuplicateResult()

        for idx, deal in enumerate(deals):
            try:
                board = self._play_board(idx, deal, agent_a, agent_b)
                result.boards.append(board)
            except Exception:
                logger.exception("Error playing board %d, skipping.", idx)

        return result

    # -----------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------

    @staticmethod
    def _play_board(
        deal_index: int,
        deal: Deal,
        agent_a: Agent,
        agent_b: Agent,
    ) -> BoardResult:
        """Play one deal from both sides."""
        # --- Round 1: A = NS, B = EW ---
        agent_a.reset()
        agent_b.reset()

        agents_ns_a = {
            Direction.NORTH: agent_a,
            Direction.SOUTH: agent_a,
            Direction.EAST: agent_b,
            Direction.WEST: agent_b,
        }
        game1 = Game(deal)
        result1 = game1.run_with_agents(agents_ns_a, agents_ns_a)

        # --- Round 2: B = NS, A = EW ---
        agent_a.reset()
        agent_b.reset()

        agents_ns_b = {
            Direction.NORTH: agent_b,
            Direction.SOUTH: agent_b,
            Direction.EAST: agent_a,
            Direction.WEST: agent_a,
        }
        game2 = Game(deal)
        result2 = game2.run_with_agents(agents_ns_b, agents_ns_b)

        return BoardResult(
            deal_index=deal_index,
            ns_a_result=result1,
            ns_b_result=result2,
        )
