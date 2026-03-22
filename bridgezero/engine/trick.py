"""Trick-taking logic and card play validation."""

from __future__ import annotations

from dataclasses import dataclass, field

from bridgezero.engine.types import (
    Card,
    Contract,
    Direction,
    Hand,
    Strain,
    Suit,
    Trick,
)


@dataclass
class PlayState:
    """Manages the card play phase of a bridge deal.

    After the auction, the opening leader plays a card, then dummy is exposed.
    The declarer plays cards from both their hand and dummy.
    """
    contract: Contract
    hands: dict[Direction, Hand]  # mutable copies — cards removed as played
    tricks: list[Trick] = field(default_factory=list)
    ns_tricks_won: int = 0
    ew_tricks_won: int = 0

    def __post_init__(self) -> None:
        # Deep copy hands so we don't mutate the original deal
        self.hands = {d: h.copy() for d, h in self.hands.items()}
        # Start first trick with opening leader
        leader = self.contract.declarer.lho
        trump = self.contract.strain if self.contract.strain != Strain.NOTRUMP else None
        self.tricks.append(Trick(leader=leader, trump=trump))

    @property
    def trump(self) -> Strain | None:
        return self.contract.strain if self.contract.strain != Strain.NOTRUMP else None

    @property
    def dummy(self) -> Direction:
        return self.contract.declarer.partner

    @property
    def current_player(self) -> Direction:
        """Who needs to play next (or act on behalf of dummy)."""
        if self.is_complete:
            return self.contract.declarer  # doesn't matter
        return self.current_trick.current_player

    @property
    def acting_player(self) -> Direction:
        """Who actually decides: declarer controls dummy's plays."""
        cp = self.current_player
        if cp == self.dummy:
            return self.contract.declarer
        return cp

    @property
    def current_trick(self) -> Trick:
        return self.tricks[-1]

    @property
    def tricks_played(self) -> int:
        """Number of completed tricks."""
        return sum(1 for t in self.tricks if t.is_complete)

    @property
    def is_complete(self) -> bool:
        return self.tricks_played == 13

    @property
    def declarer_tricks(self) -> int:
        declaring_pair = self.contract.declarer.pair
        if declaring_pair.value == 0:  # NS
            return self.ns_tricks_won
        return self.ew_tricks_won

    def legal_cards(self) -> list[Card]:
        """Legal cards for the current player."""
        if self.is_complete:
            return []

        player = self.current_player
        hand = self.hands[player]
        trick = self.current_trick

        if not trick.cards:
            # Leading: any card is legal
            return hand.cards()

        # Must follow suit if possible
        lead_suit = trick.lead_suit
        assert lead_suit is not None
        in_suit = hand.cards_in_suit(lead_suit)
        if in_suit:
            return in_suit

        # Can't follow suit: play anything
        return hand.cards()

    def play_card(self, card: Card) -> None:
        """Play a card. Raises ValueError if illegal."""
        if self.is_complete:
            raise ValueError("All 13 tricks have been played")

        player = self.current_player
        hand = self.hands[player]

        if card not in hand:
            raise ValueError(f"{player!r} does not have {card!r}")

        legal = self.legal_cards()
        if card not in legal:
            raise ValueError(
                f"Illegal play {card!r} by {player!r}. Must follow suit. "
                f"Legal: {[repr(c) for c in legal]}"
            )

        # Play the card
        trick = self.current_trick
        trick.play(player, card)
        hand.remove(card)

        # Check if trick is complete
        if trick.is_complete:
            winner = trick.winner
            if winner.pair.value == 0:  # NS
                self.ns_tricks_won += 1
            else:
                self.ew_tricks_won += 1

            # Start next trick if not done
            if self.tricks_played < 13:
                trump = self.trump
                self.tricks.append(Trick(leader=winner, trump=trump))

    def cards_played(self) -> list[Card]:
        """All cards played so far, in order."""
        result = []
        for trick in self.tricks:
            for _, card in trick.cards:
                result.append(card)
        return result

    def visible_cards(self, viewer: Direction) -> dict[Direction, Hand | None]:
        """What a given viewer can see.

        Declarer and dummy see each other's hands.
        Defenders see their own hand + dummy.
        """
        result: dict[Direction, Hand | None] = {}
        dummy = self.dummy
        declarer = self.contract.declarer

        for d in Direction:
            if d == viewer:
                result[d] = self.hands[d]
            elif d == dummy and self.tricks_played >= 0:
                # Dummy is always visible after opening lead
                result[d] = self.hands[d]
            elif viewer in (declarer, dummy) and d in (declarer, dummy):
                # Declarer/dummy see each other
                result[d] = self.hands[d]
            else:
                result[d] = None  # Hidden

        return result

    def __repr__(self) -> str:
        return (
            f"PlayState(contract={self.contract!r}, "
            f"tricks={self.tricks_played}/13, "
            f"NS={self.ns_tricks_won} EW={self.ew_tricks_won})"
        )
