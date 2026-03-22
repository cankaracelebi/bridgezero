"""Tests for core bridge types."""

import pytest
from bridgezero.engine.types import (
    Card, Call, CallType, Contract, Deal, Direction, DoubledState,
    Hand, Pair, Rank, Strain, Suit, Trick, Vulnerability,
    PASS, DOUBLE, REDOUBLE, NUM_CALLS,
)


class TestDirection:
    def test_partner(self):
        assert Direction.NORTH.partner == Direction.SOUTH
        assert Direction.EAST.partner == Direction.WEST

    def test_lho_rho(self):
        assert Direction.NORTH.lho == Direction.EAST
        assert Direction.NORTH.rho == Direction.WEST

    def test_pair(self):
        assert Direction.NORTH.pair == Pair.NS
        assert Direction.EAST.pair == Pair.EW
        assert Direction.SOUTH.pair == Pair.NS
        assert Direction.WEST.pair == Pair.EW

    def test_next(self):
        assert Direction.NORTH.next() == Direction.EAST
        assert Direction.WEST.next() == Direction.NORTH


class TestVulnerability:
    def test_none(self):
        v = Vulnerability.NONE
        assert not v.is_vulnerable(Pair.NS)
        assert not v.is_vulnerable(Pair.EW)

    def test_both(self):
        v = Vulnerability.BOTH
        assert v.is_vulnerable(Pair.NS)
        assert v.is_vulnerable(Pair.EW)

    def test_ns(self):
        v = Vulnerability.NS
        assert v.is_vulnerable(Pair.NS)
        assert not v.is_vulnerable(Pair.EW)


class TestCard:
    def test_index_range(self):
        for s in Suit:
            for r in Rank:
                c = Card(s, r)
                assert 0 <= c.index < 52

    def test_index_roundtrip(self):
        for i in range(52):
            c = Card.from_index(i)
            assert c.index == i

    def test_from_str(self):
        assert Card.from_str("AS") == Card(Suit.SPADES, Rank.ACE)
        assert Card.from_str("2c") == Card(Suit.CLUBS, Rank.TWO)
        assert Card.from_str("TH") == Card(Suit.HEARTS, Rank.TEN)

    def test_hcp(self):
        assert Card(Suit.SPADES, Rank.ACE).rank.hcp == 4
        assert Card(Suit.HEARTS, Rank.KING).rank.hcp == 3
        assert Card(Suit.DIAMONDS, Rank.QUEEN).rank.hcp == 2
        assert Card(Suit.CLUBS, Rank.JACK).rank.hcp == 1
        assert Card(Suit.SPADES, Rank.TEN).rank.hcp == 0


class TestHand:
    def test_13_cards(self):
        cards = [Card.from_index(i) for i in range(13)]
        h = Hand(cards)
        assert len(h) == 13

    def test_add_remove(self):
        h = Hand()
        c = Card(Suit.SPADES, Rank.ACE)
        h.add(c)
        assert c in h
        assert len(h) == 1
        h.remove(c)
        assert c not in h
        assert len(h) == 0

    def test_suit_length(self):
        cards = [Card(Suit.SPADES, Rank(i)) for i in range(5)]
        cards += [Card(Suit.HEARTS, Rank(i)) for i in range(4)]
        cards += [Card(Suit.DIAMONDS, Rank(i)) for i in range(3)]
        cards += [Card(Suit.CLUBS, Rank(i)) for i in range(1)]
        h = Hand(cards)
        assert h.suit_length(Suit.SPADES) == 5
        assert h.suit_length(Suit.HEARTS) == 4
        assert h.suit_length(Suit.DIAMONDS) == 3
        assert h.suit_length(Suit.CLUBS) == 1

    def test_hcp(self):
        # Hand with all four aces = 16 HCP
        cards = [Card(s, Rank.ACE) for s in Suit]
        cards += [Card(Suit.SPADES, Rank(i)) for i in range(9)]  # fill to 13
        h = Hand(cards)
        assert h.hcp() == 16

    def test_distribution(self):
        cards = [Card(Suit.SPADES, Rank(i)) for i in range(4)]
        cards += [Card(Suit.HEARTS, Rank(i)) for i in range(3)]
        cards += [Card(Suit.DIAMONDS, Rank(i)) for i in range(3)]
        cards += [Card(Suit.CLUBS, Rank(i)) for i in range(3)]
        h = Hand(cards)
        assert h.distribution() == (4, 3, 3, 3)
        assert h.is_balanced()

    def test_binary(self):
        cards = [Card.from_index(0), Card.from_index(51)]
        h = Hand(cards)
        binary = h.to_binary()
        assert len(binary) == 52
        assert binary[0] == 1
        assert binary[51] == 1
        assert sum(binary) == 2

    def test_copy_independence(self):
        h = Hand([Card(Suit.SPADES, Rank.ACE)])
        h2 = h.copy()
        h2.remove(Card(Suit.SPADES, Rank.ACE))
        assert Card(Suit.SPADES, Rank.ACE) in h
        assert Card(Suit.SPADES, Rank.ACE) not in h2


class TestCall:
    def test_num_calls(self):
        assert NUM_CALLS == 38

    def test_index_roundtrip(self):
        for i in range(NUM_CALLS):
            c = Call.from_index(i)
            assert c.index == i

    def test_special_calls(self):
        assert PASS.index == 0
        assert DOUBLE.index == 1
        assert REDOUBLE.index == 2

    def test_bid_ordering(self):
        c1 = Call.make_bid(1, Strain.CLUBS)
        c2 = Call.make_bid(1, Strain.NOTRUMP)
        c3 = Call.make_bid(2, Strain.CLUBS)
        assert c2 > c1
        assert c3 > c2

    def test_bid_range(self):
        first = Call.make_bid(1, Strain.CLUBS)
        last = Call.make_bid(7, Strain.NOTRUMP)
        assert first.index == 3
        assert last.index == 37


class TestContract:
    def test_tricks_needed(self):
        c = Contract(3, Strain.NOTRUMP, Direction.NORTH)
        assert c.tricks_needed == 9

    def test_game(self):
        assert Contract(3, Strain.NOTRUMP, Direction.NORTH).is_game
        assert Contract(4, Strain.HEARTS, Direction.NORTH).is_game
        assert Contract(4, Strain.SPADES, Direction.NORTH).is_game
        assert Contract(5, Strain.CLUBS, Direction.NORTH).is_game
        assert not Contract(2, Strain.NOTRUMP, Direction.NORTH).is_game
        assert not Contract(3, Strain.HEARTS, Direction.NORTH).is_game

    def test_slam(self):
        assert Contract(6, Strain.NOTRUMP, Direction.NORTH).is_small_slam
        assert Contract(7, Strain.NOTRUMP, Direction.NORTH).is_grand_slam
        assert not Contract(5, Strain.NOTRUMP, Direction.NORTH).is_small_slam


class TestTrick:
    def test_winner_no_trump(self):
        t = Trick(leader=Direction.NORTH)
        t.play(Direction.NORTH, Card(Suit.HEARTS, Rank.QUEEN))
        t.play(Direction.EAST, Card(Suit.HEARTS, Rank.KING))
        t.play(Direction.SOUTH, Card(Suit.HEARTS, Rank.ACE))
        t.play(Direction.WEST, Card(Suit.HEARTS, Rank.TWO))
        assert t.winner == Direction.SOUTH

    def test_winner_trump(self):
        t = Trick(leader=Direction.NORTH, trump=Strain.SPADES)
        t.play(Direction.NORTH, Card(Suit.HEARTS, Rank.ACE))
        t.play(Direction.EAST, Card(Suit.SPADES, Rank.TWO))  # trumps
        t.play(Direction.SOUTH, Card(Suit.HEARTS, Rank.KING))
        t.play(Direction.WEST, Card(Suit.HEARTS, Rank.QUEEN))
        assert t.winner == Direction.EAST

    def test_winner_off_suit_no_trump(self):
        t = Trick(leader=Direction.NORTH)
        t.play(Direction.NORTH, Card(Suit.HEARTS, Rank.TWO))
        t.play(Direction.EAST, Card(Suit.DIAMONDS, Rank.ACE))  # off suit, doesn't win
        t.play(Direction.SOUTH, Card(Suit.HEARTS, Rank.THREE))
        t.play(Direction.WEST, Card(Suit.HEARTS, Rank.FOUR))
        assert t.winner == Direction.WEST  # highest in lead suit
