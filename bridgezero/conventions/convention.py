"""Convention base class and hand constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from bridgezero.engine.types import Call, CallType, Hand, Strain, Suit


@dataclass
class HandConstraints:
    """Constraints a hand must satisfy to be consistent with a convention.

    Attributes:
        min_hcp:     Minimum high-card points.
        max_hcp:     Maximum high-card points.
        min_length:  Minimum suit lengths, keyed by Suit.
        max_length:  Maximum suit lengths, keyed by Suit.
        balanced:    If True, hand must be balanced; False, must be unbalanced;
                     None means no constraint.
        min_total_points:  Minimum HCP + distribution points.
        max_total_points:  Maximum HCP + distribution points.
    """

    min_hcp: int = 0
    max_hcp: int = 40
    min_length: dict[Suit, int] = field(default_factory=dict)
    max_length: dict[Suit, int] = field(default_factory=dict)
    balanced: Optional[bool] = None
    min_total_points: int = 0
    max_total_points: int = 60

    def _distribution_points(self, hand: Hand) -> int:
        """Standard distribution points: void=3, singleton=2, doubleton=1."""
        pts = 0
        for suit in Suit:
            length = hand.suit_length(suit)
            if length == 0:
                pts += 3
            elif length == 1:
                pts += 2
            elif length == 2:
                pts += 1
        return pts

    def matches(self, hand: Hand) -> bool:
        """Return True if *hand* satisfies all constraints."""
        hcp = hand.hcp()
        if hcp < self.min_hcp or hcp > self.max_hcp:
            return False

        for suit, min_len in self.min_length.items():
            if hand.suit_length(suit) < min_len:
                return False

        for suit, max_len in self.max_length.items():
            if hand.suit_length(suit) > max_len:
                return False

        if self.balanced is not None:
            if self.balanced and not hand.is_balanced():
                return False
            if not self.balanced and hand.is_balanced():
                return False

        total = hcp + self._distribution_points(hand)
        if total < self.min_total_points or total > self.max_total_points:
            return False

        return True

    def describe(self) -> str:
        """Return a human-readable summary of the constraints."""
        parts: list[str] = []
        if self.min_hcp > 0 or self.max_hcp < 40:
            parts.append(f"{self.min_hcp}-{self.max_hcp} HCP")
        for suit, min_len in sorted(self.min_length.items(), key=lambda x: x[0].value):
            max_len = self.max_length.get(suit)
            if max_len is not None:
                parts.append(f"{min_len}-{max_len} {suit.symbol}")
            else:
                parts.append(f"{min_len}+ {suit.symbol}")
        for suit, max_len in sorted(self.max_length.items(), key=lambda x: x[0].value):
            if suit not in self.min_length:
                parts.append(f"at most {max_len} {suit.symbol}")
        if self.balanced is True:
            parts.append("balanced")
        elif self.balanced is False:
            parts.append("unbalanced")
        return ", ".join(parts) if parts else "no constraints"


@dataclass
class Convention:
    """A single bidding convention.

    Attributes:
        name:              Unique identifier, e.g. ``"stayman"``.
        description:       Natural-language description.
        trigger_pattern:   Auction patterns that trigger this convention.
                           Each element is a Call index (int), or a set of Call
                           indices, or the sentinel ``-1`` meaning "any call by
                           the opponents".  Patterns are matched right-to-left
                           against the auction.
        bid_meanings:      ``{call_index: NL meaning}`` for the convention's
                           component bids.
        hand_constraints:  What the bidder's hand should look like.
        responses:         Expected follow-up bids (call_index -> meaning).
        alertable:         Whether this bid must be alerted.
        source:            ``"seeded"`` for SAYC definitions or ``"emergent"``
                           for conventions mined from self-play.
        priority:          Higher priority wins when multiple conventions match.
    """

    name: str
    description: str
    trigger_pattern: list
    bid_meanings: dict[int, str]
    hand_constraints: HandConstraints
    responses: dict[int, str] = field(default_factory=dict)
    alertable: bool = True
    source: str = "seeded"
    priority: int = 0

    def matches_auction(self, auction_calls: list[int], bid_index: int) -> bool:
        """Return True if the auction up to *bid_index* matches trigger_pattern.

        The matching algorithm walks the trigger_pattern backwards from the end
        and the auction_calls backwards from bid_index.  Each pattern element
        can be:
            int   -- exact match on call index
            set   -- call index must be in the set
            -1    -- wildcard: matches any single call
            None  -- skip: matches zero or more intervening passes
        """
        if not self.trigger_pattern:
            return False

        # The portion of the auction we check (up to but not including the
        # bid at bid_index -- the trigger bid itself is the last element of
        # the trigger_pattern).
        history = auction_calls[:bid_index]
        pattern = self.trigger_pattern

        pi = len(pattern) - 1   # pattern index (walk backwards)
        hi = len(history) - 1   # history index (walk backwards)

        while pi >= 0:
            elem = pattern[pi]

            if elem is None:
                # Skip zero or more passes in the history
                while hi >= 0 and history[hi] == 0:  # 0 == Pass index
                    hi -= 1
                pi -= 1
                continue

            if hi < 0:
                # Ran out of auction history but still have pattern to match
                return False

            call_idx = history[hi]

            if isinstance(elem, set):
                if call_idx not in elem:
                    return False
            elif elem == -1:
                pass  # wildcard, any call matches
            elif call_idx != elem:
                return False

            pi -= 1
            hi -= 1

        return True

    def explain(self, call_index: int) -> str:
        """Return the NL explanation for the given call, or a fallback."""
        if call_index in self.bid_meanings:
            return self.bid_meanings[call_index]
        if call_index in self.responses:
            return self.responses[call_index]
        return self.description

    def __repr__(self) -> str:
        return f"Convention({self.name!r}, source={self.source!r})"
