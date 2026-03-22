"""Bayesian belief update from observations.

Maintains a probability distribution over hidden cards (the cards not
visible to the current player).  The prior comes from conventions and
general bridge knowledge; the likelihood is updated from each observed
bid and card play.

The belief state is a matrix P of shape (num_hidden_cards, num_hidden_hands)
where P[c, h] = probability that hidden card c is in hidden hand h.
Each row sums to 1.0 (the card must be somewhere).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from bridgezero.engine.types import (
    Card,
    Direction,
    Hand,
    Suit,
    Strain,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BeliefState
# ---------------------------------------------------------------------------

@dataclass
class BeliefState:
    """Probability distribution over hidden card locations.

    Attributes:
        hidden_cards: List of card indices (0-51) not visible to the observer.
        hidden_hands: List of directions whose hands are unknown.
        beliefs: Array of shape (len(hidden_cards), len(hidden_hands)).
                 beliefs[i, j] = P(hidden_cards[i] in hidden_hands[j]).
    """
    hidden_cards: list[int]
    hidden_hands: list[Direction]
    beliefs: np.ndarray  # shape (num_hidden, num_hands)

    @property
    def num_hidden(self) -> int:
        return len(self.hidden_cards)

    @property
    def num_hands(self) -> int:
        return len(self.hidden_hands)

    def probability(self, card_idx: int, direction: Direction) -> float:
        """P(card card_idx is in direction's hand)."""
        if card_idx not in self.hidden_cards:
            return 0.0
        if direction not in self.hidden_hands:
            return 0.0
        ci = self.hidden_cards.index(card_idx)
        hi = self.hidden_hands.index(direction)
        return float(self.beliefs[ci, hi])

    def hand_distribution(self, direction: Direction) -> np.ndarray:
        """Return 52-dim probability vector for what cards direction might hold."""
        result = np.zeros(52, dtype=np.float64)
        if direction not in self.hidden_hands:
            return result
        hi = self.hidden_hands.index(direction)
        for ci, card_idx in enumerate(self.hidden_cards):
            result[card_idx] = self.beliefs[ci, hi]
        return result

    def most_likely_hand(self, direction: Direction) -> list[int]:
        """Return the most probable card indices for direction."""
        dist = self.hand_distribution(direction)
        # Sort by probability descending, take top 13
        indices = np.argsort(dist)[::-1]
        return [int(i) for i in indices[:13] if dist[i] > 0.01]


# ---------------------------------------------------------------------------
# BeliefUpdater
# ---------------------------------------------------------------------------

class BeliefUpdater:
    """Bayesian belief update engine.

    Initialises from the visible information (own hand, dummy, played cards)
    and updates beliefs as new observations (bids, card plays) arrive.

    Usage::

        updater = BeliefUpdater(perspective=Direction.SOUTH)
        state = updater.initialize(play_state, auction)
        # After observing a card play by an opponent:
        state = updater.update_card_played(state, player, card, play_state)
    """

    def __init__(self, perspective: Direction) -> None:
        self.perspective = perspective

    # -----------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------

    def initialize(
        self,
        play_state: PlayState,
        auction: Auction,
    ) -> BeliefState:
        """Create the initial belief state from visible information.

        After the opening lead, the declarer and dummy hands are visible
        to everyone.  Defenders see their own hand and dummy, but not
        partner's hand.

        The prior is uniform: each hidden card is equally likely to be
        in any hidden hand, subject to the constraint that each hand
        has the correct number of cards.
        """
        visible = play_state.visible_cards(self.perspective)
        played = set(c.index for c in play_state.cards_played())

        # Determine known card locations
        known_card_indices: set[int] = set()
        for d, hand in visible.items():
            if hand is not None:
                for card in hand:
                    known_card_indices.add(card.index)
        known_card_indices |= played

        # Hidden cards
        all_cards = set(range(52))
        hidden_cards = sorted(all_cards - known_card_indices)

        # Hidden hands
        hidden_hands = [
            d for d in Direction
            if visible.get(d) is None
        ]

        if not hidden_cards or not hidden_hands:
            # Nothing is hidden
            return BeliefState(
                hidden_cards=[],
                hidden_hands=[],
                beliefs=np.zeros((0, 0), dtype=np.float64),
            )

        num_hidden = len(hidden_cards)
        num_hands = len(hidden_hands)

        # Uniform prior: each hidden card equally likely in any hidden hand
        # Constrained by hand sizes (each hidden hand should have ~13 - played cards)
        beliefs = np.ones((num_hidden, num_hands), dtype=np.float64) / num_hands

        # Apply suit void constraints from auction
        beliefs = self._apply_auction_prior(beliefs, hidden_cards, hidden_hands, auction)

        # Normalize rows
        beliefs = self._normalize_rows(beliefs)

        return BeliefState(
            hidden_cards=hidden_cards,
            hidden_hands=hidden_hands,
            beliefs=beliefs,
        )

    # -----------------------------------------------------------------
    # Updates
    # -----------------------------------------------------------------

    def update_card_played(
        self,
        state: BeliefState,
        player: Direction,
        card: Card,
        play_state: PlayState,
    ) -> BeliefState:
        """Update beliefs after observing a card play.

        If the player played a card, we know:
          1. They had that card (set to 1.0 for that hand, 0.0 for others).
          2. The card is no longer hidden.

        Additionally, if the player did NOT follow suit, they have a void
        in the led suit (set all cards of that suit to 0.0 for that hand).
        """
        card_idx = card.index

        if card_idx not in state.hidden_cards:
            # Card was already known (visible hand or previously played)
            return state

        if player not in state.hidden_hands:
            # Player's hand is visible, nothing to update
            return state

        # Remove the played card from hidden cards
        new_hidden_cards = [c for c in state.hidden_cards if c != card_idx]
        ci = state.hidden_cards.index(card_idx)
        hi = state.hidden_hands.index(player)

        # Update beliefs: remove the row for the played card
        new_beliefs = np.delete(state.beliefs, ci, axis=0)

        # Check for failure to follow suit (void inference)
        trick = play_state.current_trick
        if trick.lead_suit is not None and card.suit != trick.lead_suit:
            # Player has no cards in the led suit
            void_suit = trick.lead_suit
            for i, c_idx in enumerate(new_hidden_cards):
                if Card.from_index(c_idx).suit == void_suit:
                    new_beliefs[i, hi] = 0.0

        # Normalize
        new_beliefs = self._normalize_rows(new_beliefs)

        return BeliefState(
            hidden_cards=new_hidden_cards,
            hidden_hands=state.hidden_hands,
            beliefs=new_beliefs,
        )

    def update_bid(
        self,
        state: BeliefState,
        bidder: Direction,
        bid: 'Call',
        auction: Auction,
    ) -> BeliefState:
        """Update beliefs based on a bid made during the auction.

        Simple heuristic updates:
          - Opening at 1-level in a suit: bidder likely has 4+ cards in that suit.
          - Passing with no bid: bidder likely has <12 HCP.
          - Higher-level bids: stronger hands.

        These are soft adjustments -- multiply beliefs by a likelihood
        factor rather than hard constraints.
        """
        if bidder not in state.hidden_hands:
            return state

        hi = state.hidden_hands.index(bidder)

        # Only apply heuristics for actual bids (not pass/double/redouble)
        if not bid.is_bid or bid.strain is None:
            return state

        # Suit bid: increase probability of cards in bid suit
        if bid.strain != Strain.NOTRUMP:
            bid_suit = Suit(bid.strain.value)
            for i, c_idx in enumerate(state.hidden_cards):
                if Card.from_index(c_idx).suit == bid_suit:
                    # Boost probability for this hand
                    state.beliefs[i, hi] *= 1.5
                else:
                    # Slightly reduce for off-suit
                    state.beliefs[i, hi] *= 0.95

        # High-level bid: increase probability of high cards
        if bid.level >= 2:
            for i, c_idx in enumerate(state.hidden_cards):
                card = Card.from_index(c_idx)
                if card.rank.hcp > 0:
                    state.beliefs[i, hi] *= (1.0 + 0.1 * bid.level)

        state.beliefs = self._normalize_rows(state.beliefs)
        return state

    # -----------------------------------------------------------------
    # Sampling
    # -----------------------------------------------------------------

    def sample_consistent_world(
        self,
        state: BeliefState,
        rng: np.random.Generator | None = None,
    ) -> dict[Direction, list[int]]:
        """Sample one consistent world from the belief distribution.

        Returns a dict mapping each hidden hand direction to a list of
        card indices.  Uses sequential sampling: for each card, sample
        which hand it goes to (weighted by beliefs), then update the
        remaining counts.
        """
        if rng is None:
            rng = np.random.default_rng()

        if state.num_hidden == 0:
            return {d: [] for d in state.hidden_hands}

        # Determine how many cards each hidden hand should have
        hand_sizes = {d: 0 for d in state.hidden_hands}
        # Estimate from total hidden cards divided by number of hands
        cards_per_hand = state.num_hidden // max(state.num_hands, 1)
        remainder = state.num_hidden % max(state.num_hands, 1)
        for i, d in enumerate(state.hidden_hands):
            hand_sizes[d] = cards_per_hand + (1 if i < remainder else 0)

        result: dict[Direction, list[int]] = {d: [] for d in state.hidden_hands}
        remaining_capacity = dict(hand_sizes)

        # Sample each card to a hand
        card_order = rng.permutation(state.num_hidden)
        for ci in card_order:
            card_idx = state.hidden_cards[ci]
            probs = state.beliefs[ci].copy()

            # Zero out full hands
            for hi, d in enumerate(state.hidden_hands):
                if remaining_capacity[d] <= 0:
                    probs[hi] = 0.0

            total = probs.sum()
            if total < 1e-12:
                # All hands full or no probability -- assign to first available
                for hi, d in enumerate(state.hidden_hands):
                    if remaining_capacity[d] > 0:
                        probs[hi] = 1.0
                        break
                total = probs.sum()
                if total < 1e-12:
                    continue

            probs /= total
            hi = int(rng.choice(state.num_hands, p=probs))
            d = state.hidden_hands[hi]
            result[d].append(card_idx)
            remaining_capacity[d] -= 1

        return result

    def sample_worlds(
        self,
        state: BeliefState,
        n: int = 100,
        rng: np.random.Generator | None = None,
    ) -> list[dict[Direction, list[int]]]:
        """Sample n consistent worlds."""
        if rng is None:
            rng = np.random.default_rng()
        return [self.sample_consistent_world(state, rng) for _ in range(n)]

    # -----------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _normalize_rows(beliefs: np.ndarray) -> np.ndarray:
        """Normalize each row to sum to 1, handling zero-rows."""
        if beliefs.size == 0:
            return beliefs
        row_sums = beliefs.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums = np.where(row_sums < 1e-12, 1.0, row_sums)
        return beliefs / row_sums

    def _apply_auction_prior(
        self,
        beliefs: np.ndarray,
        hidden_cards: list[int],
        hidden_hands: list[Direction],
        auction: Auction,
    ) -> np.ndarray:
        """Apply soft priors from auction bids."""
        for bidder, call in auction.calls:
            if bidder not in hidden_hands:
                continue
            if not call.is_bid or call.strain is None:
                continue
            hi = hidden_hands.index(bidder)

            # Suit bid: slightly boost that suit
            if call.strain != Strain.NOTRUMP:
                bid_suit = Suit(call.strain.value)
                for ci, c_idx in enumerate(hidden_cards):
                    if Card.from_index(c_idx).suit == bid_suit:
                        beliefs[ci, hi] *= 1.3

            # Higher bids: boost honors
            if call.level >= 2:
                for ci, c_idx in enumerate(hidden_cards):
                    card = Card.from_index(c_idx)
                    if card.rank.hcp > 0:
                        beliefs[ci, hi] *= 1.1

        return beliefs
