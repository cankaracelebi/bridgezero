"""Encode hand and auction history into tensors for the bidding network.

Provides three levels of encoding:
  1. ``encode_hand_for_bidding``  -- 52-dim binary vector from a Hand.
  2. ``encode_auction_sequence``  -- per-call token ids and relative positions.
  3. ``BiddingEncoder``           -- orchestrates everything and produces the
     full tensor batch (with padding / attention masks) consumed by
     :class:`~bridgezero.bidding.network.BiddingNetwork`.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from bridgezero.engine.types import (
    Call,
    Direction,
    Hand,
    NUM_CALLS,
)
from bridgezero.engine.auction import Auction


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_AUCTION_LEN: int = 80
"""Theoretical worst-case auction length (sufficient for all legal auctions)."""

PAD_TOKEN: int = NUM_CALLS  # 38 -- used as the padding index
"""Token index reserved for padding positions.  Embedding tables must have
``NUM_CALLS + 1`` rows (indices 0..38) to accommodate this."""

NUM_POSITION_CLASSES: int = 4
"""Relative seat distance: 0 = self, 1 = LHO, 2 = partner, 3 = RHO."""


# ---------------------------------------------------------------------------
# Hand encoding
# ---------------------------------------------------------------------------

def encode_hand_for_bidding(hand: Hand) -> torch.Tensor:
    """Encode a bridge hand as a 52-dimensional binary tensor.

    Returns:
        FloatTensor of shape ``(52,)``.  Position *i* is 1.0 when the card
        with ``Card.from_index(i)`` is present in the hand.
    """
    return torch.tensor(hand.to_binary(), dtype=torch.float32)  # (52,)


# ---------------------------------------------------------------------------
# Auction encoding
# ---------------------------------------------------------------------------

def encode_auction_sequence(
    auction: Auction,
    perspective: Direction,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode an auction from a given player's perspective.

    For every call already made in the auction, produce:
      * **token**: the call index (0-37).
      * **position**: relative seat distance from *perspective* (0-3).
      * **mask**: ``True`` for real calls, ``False`` for padding.

    Calls are padded to ``MAX_AUCTION_LEN`` with ``PAD_TOKEN`` / position 0.

    Returns:
        Tuple of three tensors, each of shape ``(MAX_AUCTION_LEN,)``:
            - ``tokens``    LongTensor  -- call indices (PAD_TOKEN for padding)
            - ``positions`` LongTensor  -- relative seat ids (0-3, 0 for padding)
            - ``mask``      BoolTensor  -- True where a real call exists
    """
    calls = auction.calls  # list[(Direction, Call)]
    seq_len = len(calls)

    tokens = torch.full((MAX_AUCTION_LEN,), PAD_TOKEN, dtype=torch.long)
    positions = torch.zeros(MAX_AUCTION_LEN, dtype=torch.long)
    mask = torch.zeros(MAX_AUCTION_LEN, dtype=torch.bool)

    for i, (direction, call) in enumerate(calls):
        tokens[i] = call.index
        # Relative position: 0=self, 1=LHO, 2=partner, 3=RHO
        positions[i] = (direction - perspective) % 4
        mask[i] = True

    return tokens, positions, mask


def encode_legal_mask(auction: Auction) -> torch.Tensor:
    """Produce a boolean mask over the 38 possible calls.

    Returns:
        BoolTensor of shape ``(NUM_CALLS,)`` -- True for legal calls.
    """
    raw = auction.legal_call_mask()  # list[bool] length 38
    return torch.tensor(raw, dtype=torch.bool)


# ---------------------------------------------------------------------------
# BiddingEncoder: full batch construction
# ---------------------------------------------------------------------------

class BiddingEncoder:
    """Build ready-to-feed tensors for :class:`BiddingNetwork`.

    Example usage::

        encoder = BiddingEncoder()
        batch = encoder.encode_batch(hands, auctions, perspectives)
        out = network(**batch)

    All returned tensors live on CPU; move to device as needed.
    """

    # ---- single sample --------------------------------------------------

    def encode_single(
        self,
        hand: Hand,
        auction: Auction,
        perspective: Direction,
    ) -> dict[str, torch.Tensor]:
        """Encode one (hand, auction, perspective) triple.

        Returns a dict ready for ``BiddingNetwork.forward()``:
            - ``hand``             FloatTensor ``(52,)``
            - ``auction_tokens``   LongTensor  ``(MAX_AUCTION_LEN,)``
            - ``auction_positions``LongTensor  ``(MAX_AUCTION_LEN,)``
            - ``auction_mask``     BoolTensor  ``(MAX_AUCTION_LEN,)``
                                   True for **padding** (transformer convention)
            - ``legal_mask``       BoolTensor  ``(NUM_CALLS,)``
        """
        hand_t = encode_hand_for_bidding(hand)          # (52,)
        tokens, positions, seq_mask = encode_auction_sequence(auction, perspective)
        legal = encode_legal_mask(auction)

        # PyTorch Transformer uses True = *ignore*, so invert the real-call mask
        padding_mask = ~seq_mask  # True where padding

        return {
            "hand": hand_t,
            "auction_tokens": tokens,
            "auction_positions": positions,
            "auction_mask": padding_mask,
            "legal_mask": legal,
        }

    # ---- batch ----------------------------------------------------------

    def encode_batch(
        self,
        hands: Sequence[Hand],
        auctions: Sequence[Auction],
        perspectives: Sequence[Direction],
    ) -> dict[str, torch.Tensor]:
        """Encode a batch of samples and stack into batched tensors.

        Returns the same key set as ``encode_single`` but with an extra
        leading batch dimension.
        """
        singles = [
            self.encode_single(h, a, p)
            for h, a, p in zip(hands, auctions, perspectives)
        ]
        return {
            key: torch.stack([s[key] for s in singles], dim=0)
            for key in singles[0]
        }

    # ---- variable-length efficient batching -----------------------------

    def encode_batch_variable(
        self,
        hands: Sequence[Hand],
        auctions: Sequence[Auction],
        perspectives: Sequence[Direction],
    ) -> dict[str, torch.Tensor]:
        """Like ``encode_batch`` but pads only to the longest sequence in the
        batch instead of ``MAX_AUCTION_LEN``, saving compute.

        Returns the same key names as ``encode_batch``.
        """
        batch_size = len(hands)
        max_len = max(len(a.calls) for a in auctions) if batch_size > 0 else 0
        max_len = max(max_len, 1)  # at least 1 to avoid zero-length dim

        hand_list: list[torch.Tensor] = []
        token_list: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        amask_list: list[torch.Tensor] = []
        legal_list: list[torch.Tensor] = []

        for hand, auction, persp in zip(hands, auctions, perspectives):
            hand_list.append(encode_hand_for_bidding(hand))
            tokens, positions, seq_mask = encode_auction_sequence(auction, persp)
            # Trim to max_len
            token_list.append(tokens[:max_len])
            pos_list.append(positions[:max_len])
            amask_list.append(~seq_mask[:max_len])  # invert for padding mask
            legal_list.append(encode_legal_mask(auction))

        return {
            "hand": torch.stack(hand_list, dim=0),           # (B, 52)
            "auction_tokens": torch.stack(token_list, dim=0), # (B, max_len)
            "auction_positions": torch.stack(pos_list, dim=0), # (B, max_len)
            "auction_mask": torch.stack(amask_list, dim=0),    # (B, max_len)
            "legal_mask": torch.stack(legal_list, dim=0),      # (B, 38)
        }
