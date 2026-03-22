"""Full game orchestrator: deal → auction → play → score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from bridgezero.engine.types import (
    Call,
    Card,
    Contract,
    Deal,
    Direction,
    GamePhase,
    Vulnerability,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState
from bridgezero.engine.scoring import score_contract, normalize_score


class BiddingAgent(Protocol):
    """Protocol for agents that can bid."""
    def select_bid(self, hand_idx: int, auction: Auction, deal: Deal) -> Call: ...


class PlayAgent(Protocol):
    """Protocol for agents that can play cards."""
    def select_card(self, play_state: PlayState, deal: Deal) -> Card: ...


@dataclass
class GameResult:
    """Complete result of a bridge deal."""
    deal: Deal
    auction: Auction
    play_state: PlayState | None  # None if passed out
    contract: Contract | None
    declarer_tricks: int
    raw_score: int  # positive = declaring side, negative = defending side
    ns_score: int  # positive = NS scored
    normalized_reward_ns: float  # [-1, 1] reward for NS

    @property
    def is_passed_out(self) -> bool:
        return self.contract is None


class Game:
    """Orchestrates a complete bridge deal from dealing to scoring.

    Usage:
        game = Game(deal)
        # Bidding phase
        while game.phase == GamePhase.BIDDING:
            call = agent.select_bid(...)
            game.make_call(call)
        # Playing phase
        while game.phase == GamePhase.PLAYING:
            card = agent.select_card(...)
            game.play_card(card)
        # Get result
        result = game.result()
    """

    def __init__(self, deal: Deal) -> None:
        self.deal = deal
        self.auction = Auction(dealer=deal.dealer)
        self.play_state: PlayState | None = None
        self._phase = GamePhase.BIDDING

    @property
    def phase(self) -> GamePhase:
        return self._phase

    @property
    def current_player(self) -> Direction:
        if self._phase == GamePhase.BIDDING:
            return self.auction.current_player
        if self._phase == GamePhase.PLAYING:
            assert self.play_state is not None
            return self.play_state.current_player
        raise RuntimeError(f"No current player in phase {self._phase}")

    @property
    def acting_player(self) -> Direction:
        """Who decides: during play, declarer acts for dummy."""
        if self._phase == GamePhase.BIDDING:
            return self.auction.current_player
        if self._phase == GamePhase.PLAYING:
            assert self.play_state is not None
            return self.play_state.acting_player
        raise RuntimeError(f"No acting player in phase {self._phase}")

    def make_call(self, call: Call) -> None:
        """Make a bidding call. Transitions to PLAYING or COMPLETE."""
        assert self._phase == GamePhase.BIDDING
        self.auction.make_call(call)

        if self.auction.is_complete:
            if self.auction.is_passed_out:
                self._phase = GamePhase.COMPLETE
            else:
                contract = self.auction.contract()
                assert contract is not None
                self.play_state = PlayState(
                    contract=contract,
                    hands=self.deal.hands,
                )
                self._phase = GamePhase.PLAYING

    def play_card(self, card: Card) -> None:
        """Play a card. Transitions to COMPLETE when all tricks played."""
        assert self._phase == GamePhase.PLAYING
        assert self.play_state is not None
        self.play_state.play_card(card)

        if self.play_state.is_complete:
            self._phase = GamePhase.COMPLETE

    def result(self) -> GameResult:
        """Get the final result. Must be called after game is complete."""
        assert self._phase == GamePhase.COMPLETE

        contract = self.auction.contract()

        if contract is None:
            # Passed out
            return GameResult(
                deal=self.deal,
                auction=self.auction,
                play_state=None,
                contract=None,
                declarer_tricks=0,
                raw_score=0,
                ns_score=0,
                normalized_reward_ns=0.0,
            )

        assert self.play_state is not None
        declarer_tricks = self.play_state.declarer_tricks
        raw_score = score_contract(contract, declarer_tricks, self.deal.vulnerability)

        # Convert to NS perspective
        if contract.declarer.pair.value == 0:  # NS declaring
            ns_score = raw_score
        else:  # EW declaring
            ns_score = -raw_score

        return GameResult(
            deal=self.deal,
            auction=self.auction,
            play_state=self.play_state,
            contract=contract,
            declarer_tricks=declarer_tricks,
            raw_score=raw_score,
            ns_score=ns_score,
            normalized_reward_ns=normalize_score(ns_score),
        )

    def run_with_agents(
        self,
        bidding_agents: dict[Direction, BiddingAgent],
        play_agents: dict[Direction, PlayAgent],
    ) -> GameResult:
        """Run a complete game with the given agents."""
        while self._phase == GamePhase.BIDDING:
            player = self.current_player
            call = bidding_agents[player].select_bid(
                hand_idx=player.value,
                auction=self.auction,
                deal=self.deal,
            )
            self.make_call(call)

        while self._phase == GamePhase.PLAYING:
            assert self.play_state is not None
            player = self.acting_player
            card = play_agents[player].select_card(
                play_state=self.play_state,
                deal=self.deal,
            )
            self.play_card(card)

        return self.result()
