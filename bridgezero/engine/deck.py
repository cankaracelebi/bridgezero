"""Deck management: creation, shuffling, dealing."""

from __future__ import annotations

import random
from typing import Optional

from bridgezero.engine.types import Card, Direction, Hand, Suit, Rank, Deal, Vulnerability


def full_deck() -> list[Card]:
    """Return all 52 cards in canonical order."""
    return [Card(s, r) for s in Suit for r in Rank]


def deal_random(
    dealer: Direction = Direction.NORTH,
    vulnerability: Vulnerability = Vulnerability.NONE,
    rng: Optional[random.Random] = None,
) -> Deal:
    """Deal 4 random hands of 13 cards each."""
    rng = rng or random.Random()
    cards = full_deck()
    rng.shuffle(cards)
    hands = {}
    for i, d in enumerate(Direction):
        hands[d] = Hand(cards[i * 13 : (i + 1) * 13])
    return Deal(hands=hands, dealer=dealer, vulnerability=vulnerability)


def deal_from_cards(
    north: list[Card],
    east: list[Card],
    south: list[Card],
    west: list[Card],
    dealer: Direction = Direction.NORTH,
    vulnerability: Vulnerability = Vulnerability.NONE,
) -> Deal:
    """Create a deal from explicit card lists."""
    assert len(north) == 13 and len(east) == 13 and len(south) == 13 and len(west) == 13
    all_cards = set()
    for cards in (north, east, south, west):
        for c in cards:
            assert c not in all_cards, f"Duplicate card: {c!r}"
            all_cards.add(c)
    assert len(all_cards) == 52, f"Expected 52 unique cards, got {len(all_cards)}"
    return Deal(
        hands={
            Direction.NORTH: Hand(north),
            Direction.EAST: Hand(east),
            Direction.SOUTH: Hand(south),
            Direction.WEST: Hand(west),
        },
        dealer=dealer,
        vulnerability=vulnerability,
    )
