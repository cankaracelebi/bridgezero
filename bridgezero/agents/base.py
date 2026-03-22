"""Abstract base classes for bridge agents."""

from __future__ import annotations

from abc import ABC, abstractmethod

from bridgezero.engine.types import Call, Card, Deal, Direction
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState


class Agent(ABC):
    """Base class for a bridge agent that can bid and play."""

    @abstractmethod
    def select_bid(self, hand_idx: int, auction: Auction, deal: Deal) -> Call:
        """Select a bid given the current auction state.

        Args:
            hand_idx: Index of this agent's seat (0=N, 1=E, 2=S, 3=W).
            auction: Current auction state.
            deal: The deal (agent should only look at its own hand).
        """
        ...

    @abstractmethod
    def select_card(self, play_state: PlayState, deal: Deal) -> Card:
        """Select a card to play.

        Args:
            play_state: Current play state.
            deal: The deal (agent should only look at visible cards).
        """
        ...

    def reset(self) -> None:
        """Called at the start of each new deal."""
        pass
