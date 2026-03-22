"""Tests for auction state machine."""

import pytest
from bridgezero.engine.types import (
    Call, Contract, Direction, DoubledState, Strain, PASS, DOUBLE, REDOUBLE,
)
from bridgezero.engine.auction import Auction


class TestAuction:
    def test_initial_state(self):
        a = Auction(dealer=Direction.NORTH)
        assert a.current_player == Direction.NORTH
        assert not a.is_complete
        assert a.last_bid is None

    def test_simple_auction(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        a.make_call(PASS)
        a.make_call(Call.make_bid(2, Strain.HEARTS))
        a.make_call(PASS)
        a.make_call(PASS)
        a.make_call(PASS)
        assert a.is_complete
        c = a.contract()
        assert c is not None
        assert c.level == 2
        assert c.strain == Strain.HEARTS
        assert c.declarer == Direction.NORTH  # first to bid hearts in NS

    def test_passed_out(self):
        a = Auction(dealer=Direction.EAST)
        for _ in range(4):
            a.make_call(PASS)
        assert a.is_complete
        assert a.is_passed_out
        assert a.contract() is None

    def test_four_passes_after_bid_not_passed_out(self):
        """Three passes end the auction, not four."""
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.CLUBS))
        a.make_call(PASS)
        a.make_call(PASS)
        assert not a.is_complete  # only 2 passes after bid
        a.make_call(PASS)
        assert a.is_complete

    def test_double_legal(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        legal = a.legal_calls()
        assert DOUBLE in legal  # East can double

    def test_double_illegal_by_partner(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        a.make_call(PASS)
        legal = a.legal_calls()
        assert DOUBLE not in legal  # South can't double partner

    def test_redouble(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        a.make_call(DOUBLE)
        legal = a.legal_calls()
        assert REDOUBLE in legal  # South can redouble

    def test_redouble_illegal_by_doubler_partner(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        a.make_call(DOUBLE)
        a.make_call(PASS)
        legal = a.legal_calls()
        assert REDOUBLE not in legal  # West can't redouble own side's double

    def test_bid_must_be_higher(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(2, Strain.HEARTS))
        legal = a.legal_calls()
        lower_bids = [c for c in legal if c.is_bid and c.index <= Call.make_bid(2, Strain.HEARTS).index]
        assert len(lower_bids) == 0

    def test_declarer_is_first_bidder_of_strain(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.NOTRUMP))  # N bids 1NT
        a.make_call(PASS)
        a.make_call(Call.make_bid(3, Strain.NOTRUMP))  # S bids 3NT
        a.make_call(PASS)
        a.make_call(PASS)
        a.make_call(PASS)
        c = a.contract()
        assert c.declarer == Direction.NORTH  # N was first to bid NT

    def test_doubled_state(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        assert a.doubled_state == DoubledState.UNDOUBLED
        a.make_call(DOUBLE)
        assert a.doubled_state == DoubledState.DOUBLED
        a.make_call(REDOUBLE)
        assert a.doubled_state == DoubledState.REDOUBLED

    def test_new_bid_resets_doubled(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.HEARTS))
        a.make_call(DOUBLE)
        a.make_call(Call.make_bid(2, Strain.CLUBS))
        assert a.doubled_state == DoubledState.UNDOUBLED

    def test_illegal_call_raises(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(2, Strain.HEARTS))
        with pytest.raises(ValueError):
            a.make_call(Call.make_bid(1, Strain.CLUBS))  # too low

    def test_legal_call_mask(self):
        a = Auction(dealer=Direction.NORTH)
        mask = a.legal_call_mask()
        assert len(mask) == 38
        assert mask[0]  # Pass always legal
        assert not mask[1]  # Can't double with no bid
        assert mask[3]  # 1C is legal

    def test_call_history(self):
        a = Auction(dealer=Direction.NORTH)
        a.make_call(Call.make_bid(1, Strain.CLUBS))
        a.make_call(PASS)
        history = a.call_history()
        assert history == [3, 0]  # 1C index=3, Pass index=0
