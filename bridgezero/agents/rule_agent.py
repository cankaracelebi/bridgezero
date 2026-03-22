"""Simple rule-based agent for baseline comparisons.

Implements basic SAYC-like bidding rules and simple card play heuristics.
Not meant to be competitive — just a non-random baseline.
"""

from __future__ import annotations

import random as rand_module
from typing import Optional

from bridgezero.agents.base import Agent
from bridgezero.engine.types import (
    Call,
    CallType,
    Card,
    Deal,
    Direction,
    Hand,
    Strain,
    Suit,
    PASS,
    NUM_CALLS,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState


class RuleAgent(Agent):
    """Basic rule-based agent.

    Bidding: Opens based on HCP and shape. Simple responses.
    Card play: Play highest legal card when winning, lowest when following.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = rand_module.Random(seed)

    def select_bid(self, hand_idx: int, auction: Auction, deal: Deal) -> Call:
        direction = Direction(hand_idx)
        hand = deal.hands[direction]
        legal = auction.legal_calls()

        # If only pass is legal, pass
        bids = [c for c in legal if c.is_bid]
        if not bids:
            return PASS

        hcp = hand.hcp()
        dist = hand.distribution()  # (S, H, D, C)

        # Opening bids
        if auction.last_bid is None:
            return self._opening_bid(hand, hcp, dist, bids)

        # Responding / continuing
        return self._responding_bid(hand, hcp, dist, bids, auction)

    def _opening_bid(
        self, hand: Hand, hcp: int, dist: tuple[int, ...], bids: list[Call]
    ) -> Call:
        """Simple opening bid logic."""
        if hcp < 12:
            # Weak hand — pass or preempt with long suit
            if hcp >= 6:
                for suit_idx, length in enumerate(dist):
                    if length >= 6:
                        suit_strain = Strain(suit_idx)
                        bid = Call.make_bid(2, suit_strain)
                        if bid in bids:
                            return bid
            return PASS

        # 15-17 balanced = 1NT
        if 15 <= hcp <= 17 and hand.is_balanced():
            bid = Call.make_bid(1, Strain.NOTRUMP)
            if bid in bids:
                return bid

        # Open longest suit at 1-level
        longest_suit = max(range(4), key=lambda i: (dist[i], i))
        # With 4-4 in majors, open 1H
        if dist[2] >= 4 and dist[3] >= 4:  # hearts and spades
            longest_suit = 2  # hearts
        bid = Call.make_bid(1, Strain(longest_suit))
        if bid in bids:
            return bid

        # If 1-level not available, try 2-level
        for level in range(2, 8):
            bid = Call.make_bid(level, Strain(longest_suit))
            if bid in bids:
                return bid

        return PASS

    def _responding_bid(
        self,
        hand: Hand,
        hcp: int,
        dist: tuple[int, ...],
        bids: list[Call],
        auction: Auction,
    ) -> Call:
        """Simple response logic."""
        last_bid_info = auction.last_bid
        if last_bid_info is None:
            return PASS

        last_dir, last_bid = last_bid_info
        direction = auction.current_player

        # If partner bid
        if last_dir.pair == direction.pair:
            if hcp < 6:
                return PASS

            # Raise partner's suit with support
            if last_bid.strain is not None and last_bid.strain != Strain.NOTRUMP:
                suit_idx = last_bid.strain.value
                if dist[suit_idx] >= 3:
                    raise_level = last_bid.level + 1
                    if raise_level <= 7:
                        bid = Call.make_bid(raise_level, last_bid.strain)
                        if bid in bids:
                            return bid

            # Bid NT with balanced hand and stoppers
            if hcp >= 10 and hand.is_balanced():
                for level in range(last_bid.level, 8):
                    bid = Call.make_bid(level, Strain.NOTRUMP)
                    if bid in bids:
                        return bid

            # Bid own long suit
            longest = max(range(4), key=lambda i: (dist[i], i))
            if dist[longest] >= 4:
                for level in range(1, 8):
                    bid = Call.make_bid(level, Strain(longest))
                    if bid in bids:
                        return bid

        return PASS

    def select_card(self, play_state: PlayState, deal: Deal) -> Card:
        legal = play_state.legal_cards()
        if len(legal) == 1:
            return legal[0]

        trick = play_state.current_trick

        if not trick.cards:
            # Leading: play highest card in longest suit
            player = play_state.current_player
            hand = play_state.hands[player]
            dist = hand.distribution()
            longest_suit = Suit(max(range(4), key=lambda i: dist[i]))
            in_suit = [c for c in legal if c.suit == longest_suit]
            if in_suit:
                return max(in_suit, key=lambda c: c.rank)
            return max(legal, key=lambda c: c.rank)

        # Following or discarding
        lead_suit = trick.lead_suit
        in_suit = [c for c in legal if c.suit == lead_suit]

        if in_suit:
            # Following suit: play high if we can win, low otherwise
            current_best = max(
                (c for _, c in trick.cards if c.suit == lead_suit),
                key=lambda c: c.rank,
                default=None,
            )
            if current_best:
                winners = [c for c in in_suit if c.rank > current_best.rank]
                if winners:
                    return min(winners, key=lambda c: c.rank)  # cheapest winner
            return min(in_suit, key=lambda c: c.rank)  # can't win, play low

        # Can't follow suit: play lowest card (simple discard)
        return min(legal, key=lambda c: (c.rank, c.suit))
