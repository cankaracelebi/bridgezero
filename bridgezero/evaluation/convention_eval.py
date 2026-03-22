"""Convention accuracy and consistency metrics.

Evaluates how well an agent's bidding aligns with known conventions,
whether its explanations are internally consistent, and which
conventions appear in its play.
"""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Sequence

from bridgezero.engine.types import (
    Call,
    Deal,
    Direction,
    Hand,
    Strain,
    Suit,
    Vulnerability,
    PASS,
)
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GamePhase
from bridgezero.engine.auction import Auction
from bridgezero.agents.base import Agent
from bridgezero.conventions.convention import Convention, HandConstraints

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class ConventionAccuracy:
    """Per-convention accuracy on test hands."""
    name: str
    total: int = 0
    correct: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / max(self.total, 1)


@dataclass
class RediscoveryResult:
    """Whether the agent rediscovered known conventions."""
    convention_name: str
    trigger_count: int = 0
    constraint_match_count: int = 0
    sample_size: int = 0

    @property
    def rediscovery_rate(self) -> float:
        return self.constraint_match_count / max(self.trigger_count, 1)


# ---------------------------------------------------------------------------
# ConventionEvaluator
# ---------------------------------------------------------------------------

class ConventionEvaluator:
    """Evaluates convention quality for an agent.

    Methods:
        test_known_hands: accuracy per convention on labelled test hands.
        consistency_rate: how often bid explanations match the actual hand.
        convention_usage_stats: which conventions appear during play.
        rediscovery_test: does the agent rediscover known conventions.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    # -----------------------------------------------------------------
    # Test against known hands
    # -----------------------------------------------------------------

    def test_known_hands(
        self,
        agent: Agent,
        test_hands: Sequence[tuple[Deal, Direction, Auction, Call, str]],
    ) -> dict[str, ConventionAccuracy]:
        """Test the agent on hands with known correct convention bids.

        Each entry in ``test_hands``:
          (deal, perspective, auction_state, expected_call, convention_name)

        Returns:
            dict mapping convention name -> ConventionAccuracy.
        """
        results: dict[str, ConventionAccuracy] = {}

        for deal, perspective, auction, expected, conv_name in test_hands:
            if conv_name not in results:
                results[conv_name] = ConventionAccuracy(name=conv_name)
            ca = results[conv_name]
            ca.total += 1

            agent.reset()
            try:
                predicted = agent.select_bid(
                    hand_idx=perspective.value,
                    auction=auction,
                    deal=deal,
                )
                if predicted == expected:
                    ca.correct += 1
            except Exception:
                pass  # count as incorrect

        return results

    # -----------------------------------------------------------------
    # Consistency: does the explanation match the hand?
    # -----------------------------------------------------------------

    def consistency_rate(
        self,
        agent: Agent,
        conventions: Sequence[Convention],
        num_deals: int = 500,
    ) -> float:
        """Measure how often the agent's bids are consistent with conventions.

        For each bidding decision, check if any convention's trigger pattern
        matches the auction state AND the hand satisfies that convention's
        constraints.  Count the fraction of bids where this is the case.

        Args:
            agent: Agent to evaluate.
            conventions: Known conventions to check against.
            num_deals: Number of random deals to play.

        Returns:
            Float in [0, 1] representing consistency rate.
        """
        total_bids = 0
        consistent_bids = 0

        for i in range(num_deals):
            deal = deal_random(
                dealer=Direction(i % 4),
                vulnerability=Vulnerability(i % 4),
                rng=self.rng,
            )
            agent.reset()
            game = Game(deal)

            agents = {d: agent for d in Direction}
            # Play through the auction only
            while game.phase == GamePhase.BIDDING:
                player = game.current_player
                auction = game.auction
                hand = deal.hands[player]

                bid = agent.select_bid(
                    hand_idx=player.value,
                    auction=auction,
                    deal=deal,
                )

                if bid.is_bid:
                    total_bids += 1
                    # Check consistency against all conventions
                    call_history = auction.call_history() + [bid.index]
                    bid_pos = len(call_history) - 1

                    for conv in conventions:
                        if conv.matches_auction(call_history, bid_pos):
                            if conv.hand_constraints.matches(hand):
                                consistent_bids += 1
                                break

                game.make_call(bid)

        return consistent_bids / max(total_bids, 1)

    # -----------------------------------------------------------------
    # Convention usage statistics
    # -----------------------------------------------------------------

    def convention_usage_stats(
        self,
        agent: Agent,
        conventions: Sequence[Convention],
        num_deals: int = 500,
    ) -> dict[str, int]:
        """Count how many times each convention is triggered during play.

        Args:
            agent: Agent to evaluate.
            conventions: Conventions to monitor.
            num_deals: Number of random deals.

        Returns:
            dict mapping convention name -> count.
        """
        counts: Counter[str] = Counter()

        for i in range(num_deals):
            deal = deal_random(
                dealer=Direction(i % 4),
                vulnerability=Vulnerability(i % 4),
                rng=self.rng,
            )
            agent.reset()
            game = Game(deal)

            while game.phase == GamePhase.BIDDING:
                player = game.current_player
                auction = game.auction

                bid = agent.select_bid(
                    hand_idx=player.value,
                    auction=auction,
                    deal=deal,
                )

                if bid.is_bid:
                    call_history = auction.call_history() + [bid.index]
                    bid_pos = len(call_history) - 1
                    for conv in conventions:
                        if conv.matches_auction(call_history, bid_pos):
                            counts[conv.name] += 1

                game.make_call(bid)

        return dict(counts)

    # -----------------------------------------------------------------
    # Rediscovery test
    # -----------------------------------------------------------------

    def rediscovery_test(
        self,
        agent: Agent,
        known_conventions: Sequence[Convention],
        num_deals: int = 1000,
    ) -> dict[str, RediscoveryResult]:
        """Test whether the agent rediscovers known conventions.

        For each known convention, count how often the agent makes a bid
        that matches the convention's trigger pattern AND the hand satisfies
        the convention's constraints.  High rediscovery rate means the agent
        has independently learned the convention.

        Args:
            agent: Agent to evaluate.
            known_conventions: Conventions to test for rediscovery.
            num_deals: Number of random deals.

        Returns:
            dict mapping convention name -> RediscoveryResult.
        """
        results = {
            conv.name: RediscoveryResult(convention_name=conv.name, sample_size=num_deals)
            for conv in known_conventions
        }

        for i in range(num_deals):
            deal = deal_random(
                dealer=Direction(i % 4),
                vulnerability=Vulnerability(i % 4),
                rng=self.rng,
            )
            agent.reset()
            game = Game(deal)

            while game.phase == GamePhase.BIDDING:
                player = game.current_player
                auction = game.auction
                hand = deal.hands[player]

                bid = agent.select_bid(
                    hand_idx=player.value,
                    auction=auction,
                    deal=deal,
                )

                if bid.is_bid:
                    call_history = auction.call_history() + [bid.index]
                    bid_pos = len(call_history) - 1

                    for conv in known_conventions:
                        if conv.matches_auction(call_history, bid_pos):
                            results[conv.name].trigger_count += 1
                            if conv.hand_constraints.matches(hand):
                                results[conv.name].constraint_match_count += 1

                game.make_call(bid)

        return results

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    def summary(
        self,
        known_hand_results: dict[str, ConventionAccuracy] | None = None,
        usage_stats: dict[str, int] | None = None,
        rediscovery: dict[str, RediscoveryResult] | None = None,
        consistency: float | None = None,
    ) -> str:
        """Format all results into a readable report."""
        lines = ["=" * 60, "  Convention Evaluation Report", "=" * 60]

        if consistency is not None:
            lines.append(f"\n  Consistency rate: {consistency:.1%}")

        if known_hand_results:
            lines.append("\n  Known-hand accuracy per convention:")
            lines.append(f"  {'Convention':<30} {'Accuracy':<10} {'N':<6}")
            lines.append("  " + "-" * 46)
            for name, ca in sorted(known_hand_results.items()):
                lines.append(f"  {name:<30} {ca.accuracy:.1%}      {ca.total:<6}")

        if usage_stats:
            lines.append("\n  Convention usage counts:")
            for name, count in sorted(usage_stats.items(), key=lambda x: -x[1]):
                lines.append(f"    {name:<30} {count}")

        if rediscovery:
            lines.append("\n  Rediscovery rates:")
            lines.append(f"  {'Convention':<30} {'Rate':<10} {'Triggers':<10}")
            lines.append("  " + "-" * 50)
            for name, rr in sorted(rediscovery.items()):
                lines.append(
                    f"  {name:<30} {rr.rediscovery_rate:.1%}      {rr.trigger_count:<10}"
                )

        lines.append("=" * 60)
        return "\n".join(lines)
