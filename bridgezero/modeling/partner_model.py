"""Infer partner's hand distribution from bids and plays.

Uses a combination of:
  1. Convention-based prior: what does partner's bidding sequence promise?
  2. Bayesian updates from card play observations.
  3. A small neural network (when available) that maps the auction + visible
     information to a 52-dim probability vector over partner's possible cards.

The PartnerModel is used during card play search (PIMC) to generate
more realistic worlds for Monte Carlo sampling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from bridgezero.engine.types import (
    Call,
    Card,
    Direction,
    Hand,
    Rank,
    Strain,
    Suit,
    PASS,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState
from bridgezero.modeling.belief_updater import BeliefUpdater, BeliefState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Convention-based hand constraints
# ---------------------------------------------------------------------------

@dataclass
class InferredConstraints:
    """Constraints inferred about partner's hand from the auction."""
    min_hcp: int = 0
    max_hcp: int = 40
    min_suit_lengths: dict[Suit, int] = field(default_factory=dict)
    max_suit_lengths: dict[Suit, int] = field(default_factory=dict)
    balanced: Optional[bool] = None  # True/False/None

    def to_probability_weights(self, card_idx: int) -> float:
        """Return a multiplicative weight for a card being in partner's hand.

        Higher weight means more likely to be held by partner.
        """
        card = Card.from_index(card_idx)
        weight = 1.0

        # Boost cards in suits where we expect length
        for suit, min_len in self.min_suit_lengths.items():
            if card.suit == suit and min_len >= 4:
                weight *= 1.0 + 0.2 * min_len
            elif card.suit == suit and min_len >= 3:
                weight *= 1.2

        # Boost honor cards if we expect strength
        if self.min_hcp >= 10 and card.rank.hcp > 0:
            weight *= 1.0 + 0.1 * card.rank.hcp

        # Reduce honors if weak hand expected
        if self.max_hcp <= 8 and card.rank.hcp > 0:
            weight *= 0.7

        return weight


# ---------------------------------------------------------------------------
# PartnerModel
# ---------------------------------------------------------------------------

class PartnerModel:
    """Infer partner's hand distribution from bids and plays.

    Combines convention-based priors with Bayesian card play updates to
    maintain a probability distribution over partner's possible holdings.

    Usage::

        model = PartnerModel(perspective=Direction.SOUTH)
        model.observe_auction(auction)
        dist = model.get_partner_distribution(play_state, auction)
        # dist is a 52-dim array, dist[i] = P(card i in partner's hand)
    """

    def __init__(
        self,
        perspective: Direction,
        neural_model: Optional[object] = None,
    ) -> None:
        self.perspective = perspective
        self.partner = perspective.partner
        self.neural_model = neural_model
        self._belief_updater = BeliefUpdater(perspective)
        self._constraints = InferredConstraints()
        self._belief_state: Optional[BeliefState] = None

    # -----------------------------------------------------------------
    # Auction observation
    # -----------------------------------------------------------------

    def observe_auction(self, auction: Auction) -> None:
        """Analyse the auction to infer constraints on partner's hand.

        Applies heuristic rules based on common bidding patterns:
          - Opening bids: infer HCP range and suit lengths.
          - Responses: refine constraints based on partnership context.
          - Passes: upper-bound on HCP.
        """
        self._constraints = InferredConstraints()

        partner_calls: list[tuple[int, Call]] = []
        for i, (direction, call) in enumerate(auction.calls):
            if direction == self.partner:
                partner_calls.append((i, call))

        if not partner_calls:
            return

        # Analyse first call by partner
        first_idx, first_call = partner_calls[0]

        if first_call.is_pass:
            # Partner passed -- likely <12 HCP (or trap pass)
            self._constraints.max_hcp = 12

        elif first_call.is_bid and first_call.strain is not None:
            level = first_call.level
            strain = first_call.strain

            if level == 1:
                self._constraints.min_hcp = 12
                self._constraints.max_hcp = 21
                if strain == Strain.NOTRUMP:
                    self._constraints.min_hcp = 15
                    self._constraints.max_hcp = 17
                    self._constraints.balanced = True
                elif strain != Strain.NOTRUMP:
                    suit = Suit(strain.value)
                    self._constraints.min_suit_lengths[suit] = 4
                    if suit.is_minor:
                        self._constraints.min_suit_lengths[suit] = 3

            elif level == 2:
                if strain == Strain.CLUBS:
                    # Strong 2C
                    self._constraints.min_hcp = 22
                elif strain == Strain.NOTRUMP:
                    self._constraints.min_hcp = 20
                    self._constraints.max_hcp = 21
                    self._constraints.balanced = True
                else:
                    # Weak two
                    self._constraints.min_hcp = 6
                    self._constraints.max_hcp = 11
                    suit = Suit(strain.value)
                    self._constraints.min_suit_lengths[suit] = 6

            elif level == 3:
                # Preempt
                self._constraints.min_hcp = 5
                self._constraints.max_hcp = 10
                if strain != Strain.NOTRUMP:
                    suit = Suit(strain.value)
                    self._constraints.min_suit_lengths[suit] = 7

        # Analyse subsequent calls
        for idx, call in partner_calls[1:]:
            if call.is_bid and call.strain is not None:
                # Rebid: refine constraints
                if call.strain == first_call.strain and first_call.strain is not None:
                    # Rebidding same suit: extra length
                    if call.strain != Strain.NOTRUMP:
                        suit = Suit(call.strain.value)
                        self._constraints.min_suit_lengths[suit] = max(
                            self._constraints.min_suit_lengths.get(suit, 0), 6
                        )
                elif call.strain == Strain.NOTRUMP:
                    # NT rebid: likely balanced
                    self._constraints.balanced = True
                elif call.strain != Strain.NOTRUMP:
                    # New suit: at least 4 cards
                    suit = Suit(call.strain.value)
                    self._constraints.min_suit_lengths[suit] = max(
                        self._constraints.min_suit_lengths.get(suit, 0), 4
                    )

    # -----------------------------------------------------------------
    # Distribution computation
    # -----------------------------------------------------------------

    def get_partner_distribution(
        self,
        play_state: PlayState,
        auction: Auction,
    ) -> np.ndarray:
        """Get a 52-dim probability vector for partner's hand.

        Combines:
          1. Bayesian beliefs from card play
          2. Convention-based priors from the auction
          3. Neural model output (if available)

        Returns:
            np.ndarray of shape (52,) with probabilities [0, 1].
        """
        # Initialize belief state if needed
        if self._belief_state is None:
            self._belief_state = self._belief_updater.initialize(play_state, auction)

        # Get base distribution from belief state
        dist = self._belief_state.hand_distribution(self.partner)

        # Apply convention-based priors
        for i in range(52):
            if dist[i] > 0:
                weight = self._constraints.to_probability_weights(i)
                dist[i] *= weight

        # Apply neural model if available
        if self.neural_model is not None:
            try:
                neural_dist = self._get_neural_distribution(play_state, auction)
                # Blend: 70% neural, 30% heuristic
                dist = 0.3 * dist + 0.7 * neural_dist
            except Exception:
                logger.debug("Neural partner model failed, using heuristic only.")

        # Normalize
        total = dist.sum()
        if total > 1e-10:
            dist /= total

        return dist

    def update_card_played(
        self,
        player: Direction,
        card: Card,
        play_state: PlayState,
    ) -> None:
        """Update beliefs after a card is played."""
        if self._belief_state is not None:
            self._belief_state = self._belief_updater.update_card_played(
                self._belief_state, player, card, play_state,
            )

    def reset(self) -> None:
        """Reset for a new deal."""
        self._constraints = InferredConstraints()
        self._belief_state = None

    # -----------------------------------------------------------------
    # Sampling
    # -----------------------------------------------------------------

    def sample_partner_hands(
        self,
        play_state: PlayState,
        auction: Auction,
        n: int = 100,
    ) -> list[list[int]]:
        """Sample n possible partner hands consistent with beliefs.

        Returns list of card index lists, each of length ~13 (minus played).
        """
        if self._belief_state is None:
            self._belief_state = self._belief_updater.initialize(play_state, auction)

        worlds = self._belief_updater.sample_worlds(self._belief_state, n)
        result = []
        for world in worlds:
            if self.partner in world:
                result.append(world[self.partner])
            else:
                result.append([])
        return result

    # -----------------------------------------------------------------
    # Neural model interface
    # -----------------------------------------------------------------

    def _get_neural_distribution(
        self,
        play_state: PlayState,
        auction: Auction,
    ) -> np.ndarray:
        """Call the neural model for a distribution. Returns 52-dim array."""
        # Placeholder: subclass or inject a real neural model
        # For now return uniform
        return np.ones(52, dtype=np.float64) / 52.0

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def summary(self) -> str:
        """Summarize current partner model state."""
        lines = [
            f"PartnerModel for {self.perspective.name}'s partner ({self.partner.name}):",
            f"  HCP range: {self._constraints.min_hcp}-{self._constraints.max_hcp}",
        ]
        for suit, min_len in self._constraints.min_suit_lengths.items():
            lines.append(f"  {suit.symbol}: {min_len}+ cards")
        if self._constraints.balanced is not None:
            lines.append(f"  Balanced: {self._constraints.balanced}")
        return "\n".join(lines)
