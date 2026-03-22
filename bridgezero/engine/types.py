"""Core types for Contract Bridge: cards, bids, contracts, and game state."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Directions & Vulnerability
# ---------------------------------------------------------------------------

class Direction(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3

    @property
    def partner(self) -> Direction:
        return Direction((self.value + 2) % 4)

    @property
    def lho(self) -> Direction:
        """Left-hand opponent."""
        return Direction((self.value + 1) % 4)

    @property
    def rho(self) -> Direction:
        """Right-hand opponent."""
        return Direction((self.value + 3) % 4)

    @property
    def pair(self) -> Pair:
        return Pair.NS if self in (Direction.NORTH, Direction.SOUTH) else Pair.EW

    def next(self) -> Direction:
        return Direction((self.value + 1) % 4)

    def __repr__(self) -> str:
        return self.name[0]


class Pair(IntEnum):
    NS = 0
    EW = 1

    @property
    def other(self) -> Pair:
        return Pair(1 - self.value)


class Vulnerability(IntEnum):
    NONE = 0
    NS = 1
    EW = 2
    BOTH = 3

    def is_vulnerable(self, pair: Pair) -> bool:
        if self == Vulnerability.NONE:
            return False
        if self == Vulnerability.BOTH:
            return True
        if self == Vulnerability.NS:
            return pair == Pair.NS
        return pair == Pair.EW


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------

class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

    @property
    def symbol(self) -> str:
        return "♣♦♥♠"[self.value]

    @property
    def is_major(self) -> bool:
        return self >= Suit.HEARTS

    @property
    def is_minor(self) -> bool:
        return self <= Suit.DIAMONDS

    def __repr__(self) -> str:
        return self.symbol


class Rank(IntEnum):
    TWO = 0
    THREE = 1
    FOUR = 2
    FIVE = 3
    SIX = 4
    SEVEN = 5
    EIGHT = 6
    NINE = 7
    TEN = 8
    JACK = 9
    QUEEN = 10
    KING = 11
    ACE = 12

    @property
    def symbol(self) -> str:
        return "23456789TJQKA"[self.value]

    @property
    def hcp(self) -> int:
        """High card points: A=4, K=3, Q=2, J=1."""
        if self >= Rank.JACK:
            return self.value - Rank.JACK.value + 1
        return 0

    def __repr__(self) -> str:
        return self.symbol


@dataclass(frozen=True, slots=True, order=True)
class Card:
    suit: Suit
    rank: Rank

    @property
    def index(self) -> int:
        """Unique index 0..51. Ordered: 0=2♣, 1=3♣, ..., 12=A♣, 13=2♦, ..., 51=A♠."""
        return self.suit * 13 + self.rank

    @classmethod
    def from_index(cls, idx: int) -> Card:
        return cls(Suit(idx // 13), Rank(idx % 13))

    @classmethod
    def from_str(cls, s: str) -> Card:
        """Parse '2C', 'AS', 'TH', etc."""
        s = s.strip().upper()
        rank_map = {c: Rank(i) for i, c in enumerate("23456789TJQKA")}
        suit_map = {"C": Suit.CLUBS, "D": Suit.DIAMONDS, "H": Suit.HEARTS, "S": Suit.SPADES}
        return cls(suit_map[s[-1]], rank_map[s[0]])

    def __repr__(self) -> str:
        return f"{self.rank.symbol}{self.suit.symbol}"

    def __hash__(self) -> int:
        return self.index


# ---------------------------------------------------------------------------
# Hand
# ---------------------------------------------------------------------------

class Hand:
    """A bridge hand of up to 13 cards, stored as a 64-bit bitmask for speed."""

    __slots__ = ("_bits",)

    def __init__(self, cards: list[Card] | None = None) -> None:
        self._bits: int = 0
        if cards:
            for c in cards:
                self._bits |= 1 << c.index

    @classmethod
    def from_bits(cls, bits: int) -> Hand:
        h = cls.__new__(cls)
        h._bits = bits
        return h

    def add(self, card: Card) -> None:
        self._bits |= 1 << card.index

    def remove(self, card: Card) -> None:
        self._bits &= ~(1 << card.index)

    def __contains__(self, card: Card) -> bool:
        return bool(self._bits & (1 << card.index))

    def __len__(self) -> int:
        return bin(self._bits).count("1")

    def __iter__(self):
        bits = self._bits
        while bits:
            idx = (bits & -bits).bit_length() - 1
            yield Card.from_index(idx)
            bits &= bits - 1

    def cards(self) -> list[Card]:
        return list(self)

    def cards_in_suit(self, suit: Suit) -> list[Card]:
        """Return cards in given suit, sorted by rank descending."""
        result = []
        base = suit * 13
        mask = self._bits >> base & 0x1FFF  # 13 bits for this suit
        while mask:
            idx = (mask & -mask).bit_length() - 1
            result.append(Card(suit, Rank(idx)))
            mask &= mask - 1
        result.reverse()  # highest rank first
        return result

    def suit_length(self, suit: Suit) -> int:
        base = suit * 13
        mask = self._bits >> base & 0x1FFF
        return bin(mask).count("1")

    def hcp(self) -> int:
        total = 0
        for card in self:
            total += card.rank.hcp
        return total

    def distribution(self) -> tuple[int, int, int, int]:
        """Return (spades, hearts, diamonds, clubs) lengths."""
        return (
            self.suit_length(Suit.SPADES),
            self.suit_length(Suit.HEARTS),
            self.suit_length(Suit.DIAMONDS),
            self.suit_length(Suit.CLUBS),
        )

    def is_balanced(self) -> bool:
        d = sorted(self.distribution())
        return d in ([2, 3, 3, 5], [2, 3, 4, 4], [3, 3, 3, 4])

    def to_binary(self) -> list[int]:
        """52-dim binary vector for neural network input."""
        return [(self._bits >> i) & 1 for i in range(52)]

    def copy(self) -> Hand:
        return Hand.from_bits(self._bits)

    def __repr__(self) -> str:
        parts = []
        for suit in reversed(Suit):  # Spades first
            cards = self.cards_in_suit(suit)
            if cards:
                ranks = "".join(c.rank.symbol for c in cards)
                parts.append(f"{suit.symbol}{ranks}")
        return " ".join(parts) if parts else "(empty)"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Hand):
            return NotImplemented
        return self._bits == other._bits

    def __hash__(self) -> int:
        return hash(self._bits)


# ---------------------------------------------------------------------------
# Bids & Auction
# ---------------------------------------------------------------------------

class Strain(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3
    NOTRUMP = 4

    @property
    def symbol(self) -> str:
        return "♣♦♥♠NT"[self.value] if self != Strain.NOTRUMP else "NT"

    @classmethod
    def from_suit(cls, suit: Suit) -> Strain:
        return Strain(suit.value)

    def __repr__(self) -> str:
        return self.symbol


class CallType(Enum):
    BID = "bid"
    PASS = "pass"
    DOUBLE = "double"
    REDOUBLE = "redouble"


@dataclass(frozen=True, slots=True)
class Call:
    """A single call in the auction.

    For bids: call_type=BID, level=1..7, strain=Strain
    For Pass/Double/Redouble: call_type=PASS/DOUBLE/REDOUBLE, level=0, strain=None
    """
    call_type: CallType
    level: int = 0
    strain: Optional[Strain] = None

    @property
    def index(self) -> int:
        """Unique index 0..37 for neural network encoding.

        0 = Pass, 1 = Double, 2 = Redouble
        3..37 = 1C, 1D, 1H, 1S, 1NT, 2C, ..., 7NT
        """
        if self.call_type == CallType.PASS:
            return 0
        if self.call_type == CallType.DOUBLE:
            return 1
        if self.call_type == CallType.REDOUBLE:
            return 2
        assert self.strain is not None
        return 3 + (self.level - 1) * 5 + self.strain.value

    @classmethod
    def from_index(cls, idx: int) -> Call:
        if idx == 0:
            return PASS
        if idx == 1:
            return DOUBLE
        if idx == 2:
            return REDOUBLE
        idx -= 3
        level = idx // 5 + 1
        strain = Strain(idx % 5)
        return cls(CallType.BID, level, strain)

    @classmethod
    def make_bid(cls, level: int, strain: Strain) -> Call:
        return cls(CallType.BID, level, strain)

    @property
    def is_bid(self) -> bool:
        return self.call_type == CallType.BID

    @property
    def is_pass(self) -> bool:
        return self.call_type == CallType.PASS

    @property
    def is_double(self) -> bool:
        return self.call_type == CallType.DOUBLE

    @property
    def is_redouble(self) -> bool:
        return self.call_type == CallType.REDOUBLE

    def __gt__(self, other: Call) -> bool:
        """Bid ordering: higher level or same level with higher strain."""
        if not (self.is_bid and other.is_bid):
            return NotImplemented
        return self.index > other.index

    def __ge__(self, other: Call) -> bool:
        if not (self.is_bid and other.is_bid):
            return NotImplemented
        return self.index >= other.index

    def __repr__(self) -> str:
        if self.is_pass:
            return "Pass"
        if self.is_double:
            return "X"
        if self.is_redouble:
            return "XX"
        return f"{self.level}{self.strain!r}"

    def __hash__(self) -> int:
        return self.index


# Singletons for common calls
PASS = Call(CallType.PASS)
DOUBLE = Call(CallType.DOUBLE)
REDOUBLE = Call(CallType.REDOUBLE)

# Total number of possible calls
NUM_CALLS = 38  # Pass + X + XX + 35 bids (1C..7NT)


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

class DoubledState(IntEnum):
    UNDOUBLED = 0
    DOUBLED = 1
    REDOUBLED = 2


@dataclass(frozen=True, slots=True)
class Contract:
    level: int
    strain: Strain
    declarer: Direction
    doubled: DoubledState = DoubledState.UNDOUBLED

    @property
    def tricks_needed(self) -> int:
        """Tricks needed to make the contract (6 + level)."""
        return 6 + self.level

    @property
    def is_game(self) -> bool:
        if self.strain == Strain.NOTRUMP:
            return self.level >= 3
        if self.strain in (Strain.HEARTS, Strain.SPADES):
            return self.level >= 4
        return self.level >= 5  # minors

    @property
    def is_small_slam(self) -> bool:
        return self.level == 6

    @property
    def is_grand_slam(self) -> bool:
        return self.level == 7

    def __repr__(self) -> str:
        d = ["", "X", "XX"][self.doubled]
        return f"{self.level}{self.strain!r}{d} by {self.declarer!r}"


# ---------------------------------------------------------------------------
# Trick
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Trick:
    """A single trick: up to 4 cards played, with the lead suit and winner tracking."""
    leader: Direction
    cards: list[tuple[Direction, Card]] = field(default_factory=list)
    trump: Optional[Strain] = None

    @property
    def lead_suit(self) -> Optional[Suit]:
        if not self.cards:
            return None
        return self.cards[0][1].suit

    @property
    def is_complete(self) -> bool:
        return len(self.cards) == 4

    @property
    def current_player(self) -> Direction:
        if self.is_complete:
            return self.winner
        return Direction((self.leader + len(self.cards)) % 4)

    def play(self, direction: Direction, card: Card) -> None:
        assert len(self.cards) < 4, "Trick already complete"
        assert direction == self.current_player, f"Expected {self.current_player}, got {direction}"
        self.cards.append((direction, card))

    @property
    def winner(self) -> Direction:
        """Direction that won this trick."""
        assert self.is_complete, "Trick not complete"
        lead_suit = self.lead_suit
        best_dir, best_card = self.cards[0]

        for d, c in self.cards[1:]:
            if self.trump is not None and Strain.from_suit(c.suit) == self.trump:
                if Strain.from_suit(best_card.suit) != self.trump or c.rank > best_card.rank:
                    best_dir, best_card = d, c
            elif c.suit == best_card.suit and c.rank > best_card.rank:
                if Strain.from_suit(best_card.suit) != self.trump or self.trump is None:
                    best_dir, best_card = d, c
        return best_dir

    def __repr__(self) -> str:
        plays = " ".join(f"{d!r}:{c!r}" for d, c in self.cards)
        return f"Trick({plays})"


# ---------------------------------------------------------------------------
# Game Phase
# ---------------------------------------------------------------------------

class GamePhase(Enum):
    DEALING = "dealing"
    BIDDING = "bidding"
    PLAYING = "playing"
    COMPLETE = "complete"


# ---------------------------------------------------------------------------
# Deal
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Deal:
    """A complete deal: 4 hands + metadata."""
    hands: dict[Direction, Hand]
    dealer: Direction = Direction.NORTH
    vulnerability: Vulnerability = Vulnerability.NONE

    def hand(self, direction: Direction) -> Hand:
        return self.hands[direction]

    def __repr__(self) -> str:
        parts = [f"Dealer: {self.dealer!r}  Vul: {self.vulnerability.name}"]
        for d in Direction:
            parts.append(f"  {d.name}: {self.hands[d]!r}")
        return "\n".join(parts)
