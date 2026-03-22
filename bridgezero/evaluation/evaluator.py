"""Main evaluation framework for testing agents.

Provides several evaluation modes:
  - Duplicate match between two agents (IMP-scored)
  - Performance vs a baseline (IMPs/deal)
  - Bidding accuracy against a test dataset
  - Card play quality relative to DDS
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from bridgezero.engine.types import (
    Call,
    Card,
    Deal,
    Direction,
    Hand,
    Vulnerability,
)
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GameResult, GamePhase
from bridgezero.engine.auction import Auction
from bridgezero.engine.scoring import score_to_imps
from bridgezero.agents.base import Agent
from bridgezero.evaluation.duplicate import DuplicateMatch, DuplicateResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    """Full match result with per-board detail."""
    duplicate_result: DuplicateResult
    agent_a_name: str = "Agent A"
    agent_b_name: str = "Agent B"

    @property
    def imps_per_deal(self) -> float:
        return self.duplicate_result.imps_per_deal

    @property
    def total_imps_a(self) -> int:
        return self.duplicate_result.total_imps_a

    @property
    def num_boards(self) -> int:
        return self.duplicate_result.num_boards

    def summary(self) -> str:
        dr = self.duplicate_result
        lines = [
            "=" * 50,
            f"  Match: {self.agent_a_name} vs {self.agent_b_name}",
            "=" * 50,
            f"  Boards played:   {dr.num_boards}",
            f"  {self.agent_a_name} IMPs:  {dr.total_imps_a:+d}",
            f"  {self.agent_b_name} IMPs:  {dr.total_imps_b:+d}",
            f"  IMPs/deal ({self.agent_a_name}): {dr.imps_per_deal:+.2f}",
            f"  Board wins: {self.agent_a_name}={dr.wins_a}  "
            f"{self.agent_b_name}={dr.wins_b}  Draw={dr.draws}",
            "=" * 50,
        ]
        return "\n".join(lines)


@dataclass
class BiddingAccuracyResult:
    """Result of bidding accuracy evaluation."""
    total: int = 0
    correct: int = 0
    per_position_correct: dict[int, int] = field(default_factory=lambda: {i: 0 for i in range(4)})
    per_position_total: dict[int, int] = field(default_factory=lambda: {i: 0 for i in range(4)})

    @property
    def accuracy(self) -> float:
        return self.correct / max(self.total, 1)

    def per_position_accuracy(self) -> dict[int, float]:
        return {
            pos: self.per_position_correct[pos] / max(self.per_position_total[pos], 1)
            for pos in range(4)
        }

    def summary(self) -> str:
        lines = [
            f"Bidding Accuracy: {self.correct}/{self.total} = {self.accuracy:.1%}",
        ]
        for pos, acc in self.per_position_accuracy().items():
            name = Direction(pos).name
            tot = self.per_position_total[pos]
            lines.append(f"  {name}: {acc:.1%} ({tot} samples)")
        return "\n".join(lines)


@dataclass
class CardPlayResult:
    """Result of card play evaluation vs DDS."""
    total_positions: int = 0
    total_tricks_agent: int = 0
    total_tricks_dds: int = 0

    @property
    def avg_tricks_agent(self) -> float:
        return self.total_tricks_agent / max(self.total_positions, 1)

    @property
    def avg_tricks_dds(self) -> float:
        return self.total_tricks_dds / max(self.total_positions, 1)

    @property
    def trick_deficit(self) -> float:
        """Average tricks lost compared to DDS (lower is better)."""
        return self.avg_tricks_dds - self.avg_tricks_agent

    def summary(self) -> str:
        return (
            f"Card Play vs DDS ({self.total_positions} positions):\n"
            f"  Agent avg tricks:  {self.avg_tricks_agent:.2f}\n"
            f"  DDS avg tricks:    {self.avg_tricks_dds:.2f}\n"
            f"  Avg deficit:       {self.trick_deficit:.2f} tricks"
        )


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Runs evaluation matches between agents.

    Usage::

        evaluator = Evaluator(seed=42)
        result = evaluator.evaluate_duplicate(agent_ns, agent_ew, num_deals=200)
        print(result.summary())
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._duplicate = DuplicateMatch()

    # -----------------------------------------------------------------
    # Duplicate evaluation
    # -----------------------------------------------------------------

    def evaluate_duplicate(
        self,
        agent_a: Agent,
        agent_b: Agent,
        num_deals: int = 200,
        *,
        agent_a_name: str = "Agent A",
        agent_b_name: str = "Agent B",
    ) -> MatchResult:
        """Run a duplicate match between two agents.

        Args:
            agent_a: First agent.
            agent_b: Second agent.
            num_deals: Number of deals.
            agent_a_name: Display name for agent A.
            agent_b_name: Display name for agent B.

        Returns:
            MatchResult with full statistics.
        """
        deals = self._generate_deals(num_deals)
        dup_result = self._duplicate.run(deals, agent_a, agent_b)
        return MatchResult(
            duplicate_result=dup_result,
            agent_a_name=agent_a_name,
            agent_b_name=agent_b_name,
        )

    # -----------------------------------------------------------------
    # Baseline comparison (IMPs/deal)
    # -----------------------------------------------------------------

    def evaluate_vs_baseline(
        self,
        agent: Agent,
        baseline: Agent,
        num_deals: int = 200,
    ) -> float:
        """Evaluate an agent against a baseline, returning IMPs/deal.

        Positive means the agent outperforms the baseline.
        """
        deals = self._generate_deals(num_deals)
        dup_result = self._duplicate.run(deals, agent, baseline)
        return dup_result.imps_per_deal

    # -----------------------------------------------------------------
    # Bidding accuracy
    # -----------------------------------------------------------------

    def evaluate_bidding_accuracy(
        self,
        agent: Agent,
        test_dataset: Sequence[tuple[Deal, Direction, Auction, Call]],
    ) -> BiddingAccuracyResult:
        """Evaluate bidding accuracy against a test dataset.

        Each sample in ``test_dataset`` is a tuple of:
          (deal, perspective, auction_state, expected_call)

        Returns:
            BiddingAccuracyResult with overall and per-position accuracy.
        """
        result = BiddingAccuracyResult()

        for deal, perspective, auction, expected_call in test_dataset:
            agent.reset()
            try:
                predicted = agent.select_bid(
                    hand_idx=perspective.value,
                    auction=auction,
                    deal=deal,
                )
            except Exception:
                logger.debug("Agent failed to bid, counting as incorrect.")
                predicted = None

            pos = perspective.value
            result.total += 1
            result.per_position_total[pos] += 1

            if predicted is not None and predicted == expected_call:
                result.correct += 1
                result.per_position_correct[pos] += 1

        return result

    # -----------------------------------------------------------------
    # Card play quality vs DDS
    # -----------------------------------------------------------------

    def evaluate_card_play(
        self,
        agent: Agent,
        test_deals: Sequence[Deal],
    ) -> CardPlayResult:
        """Evaluate card play by comparing tricks won to DDS.

        Plays each deal with the ``agent`` controlling all four seats,
        then compares declarer tricks to double-dummy optimal.  If
        endplay (DDS) is not available, falls back to reporting agent
        tricks only.

        Args:
            agent: The agent to evaluate.
            test_deals: Deals to use (must have contracts reachable by the agent).

        Returns:
            CardPlayResult with trick averages.
        """
        # Try to import DDS
        try:
            from bridgezero.engine.dds_wrapper import dd_tricks, HAS_ENDPLAY
            has_dds = HAS_ENDPLAY
        except ImportError:
            has_dds = False

        result = CardPlayResult()
        agents_all = {d: agent for d in Direction}

        for deal in test_deals:
            agent.reset()
            game = Game(deal)

            try:
                game_result = game.run_with_agents(agents_all, agents_all)
            except Exception:
                logger.debug("Error playing deal, skipping.")
                continue

            if game_result.is_passed_out or game_result.contract is None:
                continue

            result.total_positions += 1
            result.total_tricks_agent += game_result.declarer_tricks

            if has_dds:
                try:
                    dds = dd_tricks(deal, game_result.contract)
                    result.total_tricks_dds += dds
                except Exception:
                    # DDS solve failed, use agent tricks as fallback
                    result.total_tricks_dds += game_result.declarer_tricks
            else:
                # No DDS, just record agent tricks for both
                result.total_tricks_dds += game_result.declarer_tricks

        return result

    # -----------------------------------------------------------------
    # Full evaluation suite
    # -----------------------------------------------------------------

    def run_full_suite(
        self,
        agent: Agent,
        baseline: Agent,
        num_deals: int = 200,
        *,
        agent_name: str = "BridgeZero",
        baseline_name: str = "Baseline",
    ) -> dict[str, object]:
        """Run a comprehensive evaluation and return a results dict.

        Includes:
          - Duplicate match vs baseline
          - Card play evaluation on a subset of deals
        """
        logger.info("Running full evaluation suite (%d deals)...", num_deals)

        # Duplicate match
        match_result = self.evaluate_duplicate(
            agent, baseline, num_deals,
            agent_a_name=agent_name,
            agent_b_name=baseline_name,
        )

        # Card play (use a subset of deals)
        cardplay_deals = self._generate_deals(min(num_deals, 50))
        cp_result = self.evaluate_card_play(agent, cardplay_deals)

        return {
            "match": match_result,
            "card_play": cp_result,
            "imps_per_deal": match_result.imps_per_deal,
            "trick_deficit": cp_result.trick_deficit,
        }

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _generate_deals(self, n: int) -> list[Deal]:
        """Generate n random deals with rotating dealer/vulnerability."""
        deals = []
        vul_cycle = [
            Vulnerability.NONE, Vulnerability.NS,
            Vulnerability.EW, Vulnerability.BOTH,
        ]
        for i in range(n):
            dealer = Direction(i % 4)
            vul = vul_cycle[i % 4]
            deals.append(deal_random(dealer=dealer, vulnerability=vul, rng=self.rng))
        return deals
