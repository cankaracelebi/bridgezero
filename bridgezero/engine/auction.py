"""Auction (bidding) state machine for Contract Bridge."""

from __future__ import annotations

from dataclasses import dataclass, field

from bridgezero.engine.types import (
    Call,
    CallType,
    Contract,
    Direction,
    DoubledState,
    Strain,
    PASS,
    DOUBLE,
    REDOUBLE,
    NUM_CALLS,
)


@dataclass
class Auction:
    """Manages the bidding phase of a bridge deal.

    The auction starts with the dealer and proceeds clockwise.
    It ends when three consecutive passes follow a bid (or four passes if no bid made).
    """
    dealer: Direction
    calls: list[tuple[Direction, Call]] = field(default_factory=list)

    @property
    def current_player(self) -> Direction:
        if not self.calls:
            return self.dealer
        return Direction((self.dealer + len(self.calls)) % 4)

    @property
    def is_complete(self) -> bool:
        if len(self.calls) < 4:
            return False
        # Four passes from the start = passed out
        if all(c.is_pass for _, c in self.calls):
            return True
        # Three consecutive passes after at least one bid
        if len(self.calls) >= 4:
            last_three = [c for _, c in self.calls[-3:]]
            has_bid = any(c.is_bid for _, c in self.calls)
            return has_bid and all(c.is_pass for c in last_three)
        return False

    @property
    def is_passed_out(self) -> bool:
        """True if all four players passed (no contract)."""
        return (
            len(self.calls) == 4
            and all(c.is_pass for _, c in self.calls)
        )

    @property
    def last_bid(self) -> tuple[Direction, Call] | None:
        """The most recent actual bid (not pass/double/redouble)."""
        for d, c in reversed(self.calls):
            if c.is_bid:
                return d, c
        return None

    @property
    def last_call(self) -> tuple[Direction, Call] | None:
        """The most recent call of any kind."""
        if self.calls:
            return self.calls[-1]
        return None

    @property
    def doubled_state(self) -> DoubledState:
        """Current doubled state relative to the last bid."""
        for _, c in reversed(self.calls):
            if c.is_bid:
                return DoubledState.UNDOUBLED
            if c.is_double:
                return DoubledState.DOUBLED
            if c.is_redouble:
                return DoubledState.REDOUBLED
        return DoubledState.UNDOUBLED

    def legal_calls(self) -> list[Call]:
        """Return all legal calls for the current player."""
        if self.is_complete:
            return []

        legal = [PASS]
        player = self.current_player
        last_bid_info = self.last_bid

        # Bids: must be higher than the last bid
        if last_bid_info is None:
            # No bid yet — all bids are legal
            for i in range(3, NUM_CALLS):
                legal.append(Call.from_index(i))
        else:
            _, lb = last_bid_info
            for i in range(lb.index + 1, NUM_CALLS):
                legal.append(Call.from_index(i))

        # Double: only if last non-pass call is a bid by an opponent
        if self._can_double(player):
            legal.append(DOUBLE)

        # Redouble: only if last non-pass call is a double by an opponent
        if self._can_redouble(player):
            legal.append(REDOUBLE)

        return legal

    def legal_call_mask(self) -> list[bool]:
        """38-dim boolean mask of legal calls."""
        mask = [False] * NUM_CALLS
        for c in self.legal_calls():
            mask[c.index] = True
        return mask

    def make_call(self, call: Call) -> None:
        """Make a call. Raises ValueError if illegal."""
        legal = self.legal_calls()
        if call not in legal:
            raise ValueError(
                f"Illegal call {call!r} by {self.current_player!r}. "
                f"Legal: {[repr(c) for c in legal]}"
            )
        self.calls.append((self.current_player, call))

    def contract(self) -> Contract | None:
        """Return the final contract, or None if passed out or auction not complete."""
        if not self.is_complete or self.is_passed_out:
            return None

        last_bid_dir, last_bid = self.last_bid  # type: ignore[misc]
        strain = last_bid.strain
        assert strain is not None

        # Declarer is the first player in the declaring pair who bid this strain
        declaring_pair = last_bid_dir.pair
        declarer = None
        for d, c in self.calls:
            if c.is_bid and c.strain == strain and d.pair == declaring_pair:
                declarer = d
                break
        assert declarer is not None

        return Contract(
            level=last_bid.level,
            strain=strain,
            declarer=declarer,
            doubled=self.doubled_state,
        )

    # --- Private helpers ---

    def _last_non_pass(self) -> tuple[Direction, Call] | None:
        for d, c in reversed(self.calls):
            if not c.is_pass:
                return d, c
        return None

    def _can_double(self, player: Direction) -> bool:
        lnp = self._last_non_pass()
        if lnp is None:
            return False
        d, c = lnp
        # Can double if last non-pass action is a bid by an opponent
        return c.is_bid and d.pair != player.pair

    def _can_redouble(self, player: Direction) -> bool:
        lnp = self._last_non_pass()
        if lnp is None:
            return False
        d, c = lnp
        # Can redouble if last non-pass action is a double by an opponent
        return c.is_double and d.pair != player.pair

    def call_history(self) -> list[int]:
        """Return call indices for neural network encoding."""
        return [c.index for _, c in self.calls]

    def __repr__(self) -> str:
        if not self.calls:
            return f"Auction(dealer={self.dealer!r}, [])"
        calls_str = " ".join(f"{c!r}" for _, c in self.calls)
        return f"Auction({calls_str})"
