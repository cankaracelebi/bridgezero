"""Random agent: selects uniformly at random from legal actions."""

from __future__ import annotations

import random as rand_module
from typing import Optional

from bridgezero.agents.base import Agent
from bridgezero.engine.types import Call, Card, Deal, Direction
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState


class RandomAgent(Agent):
    """Agent that plays random legal actions."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = rand_module.Random(seed)

    def select_bid(self, hand_idx: int, auction: Auction, deal: Deal) -> Call:
        legal = auction.legal_calls()
        return self.rng.choice(legal)

    def select_card(self, play_state: PlayState, deal: Deal) -> Card:
        legal = play_state.legal_cards()
        return self.rng.choice(legal)
