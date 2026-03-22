"""WBridge5 agent wrapper using BlueChip protocol.

Provides a bridge Agent that communicates with WBridge5 via TCP using the
BlueChip bridge protocol.  Degrades gracefully if WBridge5 is not running
or not reachable.

BlueChip protocol overview:
  - TCP connection to WBridge5
  - Text-based command/response protocol
  - Seat assignment, deal distribution, bidding, and card play phases
  - Commands: NORTH/EAST/SOUTH/WEST, CARDS, BID, PLAY, etc.

Reference: http://www.bluechipbridge.co.uk/protocol.htm
"""

from __future__ import annotations

import logging
import socket
import time
from typing import Optional

from bridgezero.agents.base import Agent
from bridgezero.engine.types import (
    Call,
    CallType,
    Card,
    Deal,
    Direction,
    Hand,
    Rank,
    Strain,
    Suit,
    PASS,
    DOUBLE,
    REDOUBLE,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------

_SUIT_TO_BC = {Suit.CLUBS: "C", Suit.DIAMONDS: "D", Suit.HEARTS: "H", Suit.SPADES: "S"}
_BC_TO_SUIT = {v: k for k, v in _SUIT_TO_BC.items()}

_STRAIN_TO_BC = {
    Strain.CLUBS: "C", Strain.DIAMONDS: "D",
    Strain.HEARTS: "H", Strain.SPADES: "S",
    Strain.NOTRUMP: "NT",
}
_BC_TO_STRAIN = {v: k for k, v in _STRAIN_TO_BC.items()}

_RANK_TO_BC = {Rank(i): c for i, c in enumerate("23456789TJQKA")}
_BC_TO_RANK = {v: k for k, v in _RANK_TO_BC.items()}

_DIR_TO_BC = {
    Direction.NORTH: "North",
    Direction.EAST: "East",
    Direction.SOUTH: "South",
    Direction.WEST: "West",
}


def call_to_bluechip(call: Call) -> str:
    """Convert a Call to BlueChip protocol string."""
    if call.is_pass:
        return "PASS"
    if call.is_double:
        return "DOUBLE"
    if call.is_redouble:
        return "REDOUBLE"
    assert call.strain is not None
    return f"{call.level}{_STRAIN_TO_BC[call.strain]}"


def bluechip_to_call(text: str) -> Call:
    """Parse a BlueChip protocol bid string into a Call."""
    text = text.strip().upper()
    if text == "PASS":
        return PASS
    if text in ("DOUBLE", "DBL", "X"):
        return DOUBLE
    if text in ("REDOUBLE", "RDBL", "XX"):
        return REDOUBLE
    # Level + strain: e.g. "1C", "3NT", "7S"
    level = int(text[0])
    strain_str = text[1:]
    strain = _BC_TO_STRAIN.get(strain_str)
    if strain is None:
        raise ValueError(f"Unknown strain in BlueChip bid: {text!r}")
    return Call.make_bid(level, strain)


def card_to_bluechip(card: Card) -> str:
    """Convert a Card to BlueChip protocol string (e.g. 'SA' for Ace of Spades)."""
    return f"{_SUIT_TO_BC[card.suit]}{_RANK_TO_BC[card.rank]}"


def bluechip_to_card(text: str) -> Card:
    """Parse a BlueChip protocol card string."""
    text = text.strip().upper()
    suit = _BC_TO_SUIT[text[0]]
    rank = _BC_TO_RANK[text[1]]
    return Card(suit, rank)


def hand_to_bluechip(hand: Hand) -> str:
    """Encode a hand for BlueChip protocol (PBN-like)."""
    suits = []
    for suit in [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]:
        cards = hand.cards_in_suit(suit)
        suits.append("".join(_RANK_TO_BC[c.rank] for c in cards))
    return ".".join(suits)


# ---------------------------------------------------------------------------
# WBridge5Agent
# ---------------------------------------------------------------------------

class WBridge5Agent(Agent):
    """Agent that interfaces with WBridge5 via BlueChip TCP protocol.

    Args:
        host: WBridge5 server hostname.
        port: WBridge5 server port.
        timeout: Socket timeout in seconds.
        seat: Which seat this agent controls (set during game setup).

    Usage::

        agent = WBridge5Agent(host="localhost", port=2000)
        try:
            agent.ping()  # test connection
        except ConnectionError:
            print("WBridge5 not available")
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 2000,
        timeout: float = 10.0,
        seat: Direction | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.seat = seat
        self._sock: Optional[socket.socket] = None
        self._connected = False

    # -----------------------------------------------------------------
    # Connection management
    # -----------------------------------------------------------------

    def connect(self) -> None:
        """Establish TCP connection to WBridge5."""
        if self._connected:
            return
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(self.timeout)
            self._sock.connect((self.host, self.port))
            self._connected = True
            logger.info("Connected to WBridge5 at %s:%d", self.host, self.port)
        except (socket.error, ConnectionRefusedError) as e:
            self._connected = False
            raise ConnectionError(
                f"Cannot connect to WBridge5 at {self.host}:{self.port}: {e}"
            ) from e

    def disconnect(self) -> None:
        """Close the TCP connection."""
        if self._sock is not None:
            try:
                self._sock.close()
            except socket.error:
                pass
            self._sock = None
        self._connected = False

    def ping(self) -> bool:
        """Test if WBridge5 is reachable. Raises ConnectionError if not."""
        self.connect()
        # Send a simple handshake
        try:
            self._send("Connecting \"BridgeZero\" as ANYPL")
            response = self._recv()
            logger.debug("WBridge5 ping response: %s", response)
            return True
        except Exception as e:
            self.disconnect()
            raise ConnectionError(f"WBridge5 ping failed: {e}") from e

    # -----------------------------------------------------------------
    # Agent interface
    # -----------------------------------------------------------------

    def select_bid(self, hand_idx: int, auction: Auction, deal: Deal) -> Call:
        """Ask WBridge5 for a bid.

        If the connection is not available, falls back to passing.
        """
        if not self._connected:
            try:
                self.connect()
            except ConnectionError:
                logger.warning("WBridge5 not connected, defaulting to PASS.")
                return PASS

        direction = Direction(hand_idx)
        hand = deal.hands[direction]

        try:
            # Send current state
            self._send_deal_info(deal, direction)
            self._send_auction_state(auction)

            # Request bid
            self._send(f"{_DIR_TO_BC[direction]} to bid")
            response = self._recv()
            return bluechip_to_call(response)
        except Exception as e:
            logger.warning("WBridge5 bid request failed (%s), defaulting to PASS.", e)
            return PASS

    def select_card(self, play_state: PlayState, deal: Deal) -> Card:
        """Ask WBridge5 for a card play.

        Falls back to the first legal card if the connection fails.
        """
        legal = play_state.legal_cards()
        if not legal:
            raise ValueError("No legal cards")

        if not self._connected:
            try:
                self.connect()
            except ConnectionError:
                logger.warning("WBridge5 not connected, playing first legal card.")
                return legal[0]

        player = play_state.current_player

        try:
            self._send(f"{_DIR_TO_BC[player]} to play")
            response = self._recv()
            card = bluechip_to_card(response)

            # Validate the card is legal
            if card in legal:
                return card
            logger.warning(
                "WBridge5 returned illegal card %s, playing first legal.", card
            )
            return legal[0]
        except Exception as e:
            logger.warning("WBridge5 play request failed (%s), playing first legal.", e)
            return legal[0]

    def reset(self) -> None:
        """Reset for a new deal. Optionally reconnect."""
        pass

    # -----------------------------------------------------------------
    # Protocol helpers
    # -----------------------------------------------------------------

    def _send(self, message: str) -> None:
        """Send a message over TCP."""
        if self._sock is None:
            raise ConnectionError("Not connected")
        data = (message + "\r\n").encode("ascii")
        self._sock.sendall(data)
        logger.debug("-> WBridge5: %s", message)

    def _recv(self) -> str:
        """Receive a response line from WBridge5."""
        if self._sock is None:
            raise ConnectionError("Not connected")
        data = b""
        while not data.endswith(b"\r\n"):
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("Connection closed by WBridge5")
            data += chunk
        response = data.decode("ascii").strip()
        logger.debug("<- WBridge5: %s", response)
        return response

    def _send_deal_info(self, deal: Deal, perspective: Direction) -> None:
        """Send deal information to WBridge5."""
        hand = deal.hands[perspective]
        self._send(f"Cards {_DIR_TO_BC[perspective]} {hand_to_bluechip(hand)}")

    def _send_auction_state(self, auction: Auction) -> None:
        """Send the current auction history."""
        if not auction.calls:
            return
        bids = " ".join(call_to_bluechip(c) for _, c in auction.calls)
        self._send(f"Auction {bids}")

    def __del__(self) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        status = "connected" if self._connected else "disconnected"
        return f"WBridge5Agent({self.host}:{self.port}, {status})"
