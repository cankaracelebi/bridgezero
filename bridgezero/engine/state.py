"""Observation tensor construction for neural network input."""

from __future__ import annotations

import numpy as np

from bridgezero.engine.types import (
    Card,
    Direction,
    Hand,
    Strain,
    Suit,
    Vulnerability,
    NUM_CALLS,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState


def encode_hand(hand: Hand) -> np.ndarray:
    """Encode a hand as a 52-dim binary vector."""
    return np.array(hand.to_binary(), dtype=np.float32)


def encode_vulnerability(vul: Vulnerability, perspective: Direction) -> np.ndarray:
    """Encode vulnerability as 4-dim vector: [we_vul, they_vul, ns_vul, ew_vul]."""
    pair = perspective.pair
    we_vul = float(vul.is_vulnerable(pair))
    they_vul = float(vul.is_vulnerable(pair.other))
    ns_vul = float(vul.is_vulnerable(pair) if pair.value == 0 else vul.is_vulnerable(pair.other))
    ew_vul = float(vul.is_vulnerable(pair.other) if pair.value == 0 else vul.is_vulnerable(pair))
    return np.array([we_vul, they_vul, ns_vul, ew_vul], dtype=np.float32)


def encode_auction(auction: Auction, perspective: Direction) -> np.ndarray:
    """Encode auction history for bidding network input.

    Returns a (max_auction_len, NUM_CALLS + 4) tensor where each row is:
    - One-hot call encoding (38 dims)
    - Relative position of caller (4 dims: self, LHO, partner, RHO)

    Padded to max_auction_len=80 (max possible auction length).
    """
    max_len = 80
    call_dim = NUM_CALLS + 4  # 38 + 4 = 42

    result = np.zeros((max_len, call_dim), dtype=np.float32)

    for i, (direction, call) in enumerate(auction.calls):
        if i >= max_len:
            break
        # One-hot call
        result[i, call.index] = 1.0
        # Relative position
        rel_pos = (direction - perspective) % 4
        result[i, NUM_CALLS + rel_pos] = 1.0

    return result


def encode_auction_flat(auction: Auction) -> np.ndarray:
    """Flat auction encoding: 318-dim vector (matching baseline papers).

    For each of 4 positions (relative to dealer), encode which calls were made.
    Plus compact sequence encoding.
    """
    # Per-position bid history: 4 positions x 38 calls = 152 dims
    # Mark which calls each position has made
    position_calls = np.zeros((4, NUM_CALLS), dtype=np.float32)
    for direction, call in auction.calls:
        pos = direction.value
        position_calls[pos, call.index] = 1.0

    # Sequential encoding: last 10 calls as indices (normalized)
    seq = np.zeros(10, dtype=np.float32)
    history = auction.call_history()
    for i, idx in enumerate(history[-10:]):
        seq[i] = (idx + 1) / NUM_CALLS

    return np.concatenate([position_calls.flatten(), seq])


def encode_bidding_observation(
    hand: Hand,
    auction: Auction,
    vulnerability: Vulnerability,
    perspective: Direction,
) -> np.ndarray:
    """Full bidding observation vector.

    Components:
    - Hand: 52 dims
    - Vulnerability: 4 dims
    - Dealer position (one-hot relative): 4 dims
    - Auction history (flat): 162 dims
    Total: 222 dims (compact) — expandable with auction sequence tensor
    """
    hand_enc = encode_hand(hand)
    vul_enc = encode_vulnerability(vulnerability, perspective)

    # Dealer relative to perspective
    dealer_rel = np.zeros(4, dtype=np.float32)
    dealer_rel[(auction.dealer - perspective) % 4] = 1.0

    auction_enc = encode_auction_flat(auction)

    return np.concatenate([hand_enc, vul_enc, dealer_rel, auction_enc])


def encode_play_observation(
    play_state: PlayState,
    perspective: Direction,
    auction: Auction,
    vulnerability: Vulnerability,
) -> np.ndarray:
    """Full card play observation vector.

    Components:
    - Own hand remaining: 52 dims
    - Dummy hand remaining: 52 dims
    - Cards played (all): 52 dims (binary)
    - Cards played per hand (visible): 4 x 52 = 208 dims
    - Current trick cards: 4 x 52 = 208 dims
    - Tricks won: 2 dims (NS, EW normalized by 13)
    - Contract info: 12 dims (level one-hot 7, strain one-hot 5)
    - Vulnerability: 4 dims
    - Compact auction summary: 162 dims
    Total: ~752 dims
    """
    parts = []

    # Own hand (52)
    own_hand = play_state.hands[perspective]
    parts.append(encode_hand(own_hand))

    # Dummy hand (52)
    dummy = play_state.dummy
    dummy_hand = play_state.hands[dummy]
    parts.append(encode_hand(dummy_hand))

    # All cards played (52)
    played = np.zeros(52, dtype=np.float32)
    for card in play_state.cards_played():
        played[card.index] = 1.0
    parts.append(played)

    # Cards played by each hand (4 x 52 = 208)
    for d in Direction:
        d_played = np.zeros(52, dtype=np.float32)
        for trick in play_state.tricks:
            for td, tc in trick.cards:
                if td == d:
                    d_played[tc.index] = 1.0
        parts.append(d_played)

    # Current trick (4 x 52 = 208)
    current = play_state.current_trick
    for i in range(4):
        card_vec = np.zeros(52, dtype=np.float32)
        if i < len(current.cards):
            _, card = current.cards[i]
            card_vec[card.index] = 1.0
        parts.append(card_vec)

    # Tricks won (2)
    parts.append(np.array([
        play_state.ns_tricks_won / 13.0,
        play_state.ew_tricks_won / 13.0,
    ], dtype=np.float32))

    # Contract info (12)
    level_oh = np.zeros(7, dtype=np.float32)
    level_oh[play_state.contract.level - 1] = 1.0
    strain_oh = np.zeros(5, dtype=np.float32)
    strain_oh[play_state.contract.strain.value] = 1.0
    parts.append(level_oh)
    parts.append(strain_oh)

    # Vulnerability (4)
    parts.append(encode_vulnerability(vulnerability, perspective))

    # Auction summary (162)
    parts.append(encode_auction_flat(auction))

    return np.concatenate(parts)


# Observation dimension constants
BIDDING_OBS_DIM = 222  # hand(52) + vul(4) + dealer(4) + auction(162)
PLAY_OBS_DIM = 752  # approximate, depends on exact encoding
