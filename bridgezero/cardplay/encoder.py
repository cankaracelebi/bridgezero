"""Card play state encoding for neural networks.

Wraps bridgezero.engine.state encoding functions and adds torch tensor conversion.
Handles declarer vs defender perspectives: declarer sees 26 cards (own + dummy),
defender sees 13 + dummy but not partner's hand.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from bridgezero.engine.types import (
    Card,
    Contract,
    Direction,
    Hand,
    Strain,
    Suit,
    Vulnerability,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState
from bridgezero.engine.state import (
    encode_hand,
    encode_vulnerability,
    encode_auction_flat,
    encode_play_observation,
    PLAY_OBS_DIM,
)


def encode_play_state(
    play_state: PlayState,
    perspective: Direction,
    auction: Auction,
    vulnerability: Vulnerability,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Encode card play state as a dict of tensors for neural network input.

    The base observation comes from ``encode_play_observation`` in the engine
    state module (752 dims).  This wrapper adds:
      - Torch tensor conversion with configurable device/dtype.
      - A ``role`` indicator (1.0 for declarer side, 0.0 for defender).
      - A ``legal_mask`` over 52 cards.
      - An ``information_set`` tensor that marks which cards the player can see.

    Declarer sees own 13 + dummy 13 = 26 known cards.
    Defender sees own 13 + dummy 13 = 26 known cards, but does NOT see partner.

    Returns:
        Dictionary with keys:
            obs        : float tensor [PLAY_OBS_DIM]  (752)
            legal_mask : bool  tensor [52]
            role       : float tensor [1]   (1.0 = declarer side)
            known_cards: float tensor [52]  (binary, 1 where card location is known)
    """
    # Base observation (numpy)
    obs_np = encode_play_observation(play_state, perspective, auction, vulnerability)
    obs = torch.as_tensor(obs_np, dtype=dtype, device=device)

    # Legal card mask
    legal_cards = play_state.legal_cards()
    legal_mask = torch.zeros(52, dtype=torch.bool, device=device)
    for card in legal_cards:
        legal_mask[card.index] = True

    # Role indicator: are we on the declaring side?
    declarer = play_state.contract.declarer
    dummy = play_state.dummy
    is_declarer_side = perspective in (declarer, dummy)
    role = torch.tensor([float(is_declarer_side)], dtype=dtype, device=device)

    # Known cards bitmap: own hand + dummy hand + all played cards
    known_cards = torch.zeros(52, dtype=dtype, device=device)

    # Own hand is always visible
    for card in play_state.hands[perspective]:
        known_cards[card.index] = 1.0

    # Dummy hand is visible to everyone once play starts
    dummy_hand = play_state.hands[dummy]
    for card in dummy_hand:
        known_cards[card.index] = 1.0

    # Declarer also sees their own full hand (already covered), and dummy does
    # too via the above.  For completeness: if perspective IS the declarer,
    # they see both their own hand and dummy (covered).  If perspective is
    # dummy, they also see declarer's hand.
    if perspective == dummy:
        for card in play_state.hands[declarer]:
            known_cards[card.index] = 1.0

    # All played cards are known to everyone
    for card in play_state.cards_played():
        known_cards[card.index] = 1.0

    return {
        "obs": obs,
        "legal_mask": legal_mask,
        "role": role,
        "known_cards": known_cards,
    }


def encode_full_deal(
    hands: dict[Direction, Hand],
    contract: Contract,
    vulnerability: Vulnerability,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode a full deal for the trick estimator (perfect information).

    Layout (222 dims total):
        4 x 52 = 208 dims  : one-hot hand for each direction (N, E, S, W)
        7 dims              : contract level one-hot (1-7)
        5 dims              : contract strain one-hot (C, D, H, S, NT)
        2 dims              : vulnerability (declarer side vul, defending side vul)

    This is the input format for :class:`TrickEstimator`.
    """
    parts: list[np.ndarray] = []

    # 4 hands, 52 each
    for d in Direction:
        parts.append(encode_hand(hands[d]))

    # Contract level one-hot (7)
    level_oh = np.zeros(7, dtype=np.float32)
    level_oh[contract.level - 1] = 1.0
    parts.append(level_oh)

    # Contract strain one-hot (5)
    strain_oh = np.zeros(5, dtype=np.float32)
    strain_oh[contract.strain.value] = 1.0
    parts.append(strain_oh)

    # Vulnerability (2): declarer vul, defender vul
    decl_pair = contract.declarer.pair
    decl_vul = float(vulnerability.is_vulnerable(decl_pair))
    def_vul = float(vulnerability.is_vulnerable(decl_pair.other))
    parts.append(np.array([decl_vul, def_vul], dtype=np.float32))

    vec = np.concatenate(parts)
    return torch.as_tensor(vec, dtype=dtype, device=device)


# Dimension constants
FULL_DEAL_DIM = 4 * 52 + 7 + 5 + 2  # 222
