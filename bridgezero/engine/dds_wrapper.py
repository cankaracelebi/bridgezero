"""Interface to endplay's Double Dummy Solver (DDS).

Provides fast double-dummy analysis for:
- Evaluating contracts (how many tricks can declarer make with perfect play?)
- Generating training data (DDS tables for supervised learning)
- Par contract calculation
"""

from __future__ import annotations

from typing import Optional
import logging

from bridgezero.engine.types import (
    Card,
    Contract,
    Deal,
    Direction,
    Hand,
    Strain,
    Suit,
    Rank,
    Vulnerability,
)

logger = logging.getLogger(__name__)

# Try to import endplay — gracefully degrade if not available
try:
    from endplay.dds import calc_dd_table, par
    from endplay.types import Deal as EPDeal, Player as EPPlayer, Denom as EPDenom
    HAS_ENDPLAY = True
except ImportError:
    HAS_ENDPLAY = False
    logger.warning("endplay not installed — DDS functions unavailable. Install with: pip install endplay")


def _direction_to_ep(d: Direction) -> "EPPlayer":
    """Convert our Direction to endplay Player."""
    return EPPlayer(d.value)


def _strain_to_ep(s: Strain) -> "EPDenom":
    """Convert our Strain to endplay Denom."""
    # endplay: spades=0, hearts=1, diamonds=2, clubs=3, nt=4
    mapping = {
        Strain.SPADES: 0,
        Strain.HEARTS: 1,
        Strain.DIAMONDS: 2,
        Strain.CLUBS: 3,
        Strain.NOTRUMP: 4,
    }
    return EPDenom(mapping[s])


def _deal_to_ep(deal: Deal) -> "EPDeal":
    """Convert our Deal to endplay Deal using PBN format."""
    # Build PBN string: "N:SAK.HQ.DAKJ.C987 ..."
    pbn_hands = []
    for d in [Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST]:
        hand = deal.hands[d]
        suits = []
        for suit in [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]:
            cards = hand.cards_in_suit(suit)
            suits.append("".join(c.rank.symbol for c in cards))
        pbn_hands.append(".".join(suits))
    pbn = "N:" + " ".join(pbn_hands)
    return EPDeal(pbn)


def solve_deal(deal: Deal) -> dict[tuple[Strain, Direction], int]:
    """Compute the full DD table: tricks for each strain/declarer combination.

    Returns dict mapping (strain, declarer) -> tricks_taken (0-13).
    """
    if not HAS_ENDPLAY:
        raise RuntimeError("endplay not installed")

    ep_deal = _deal_to_ep(deal)
    table = calc_dd_table(ep_deal)

    result = {}
    strain_order = [Strain.SPADES, Strain.HEARTS, Strain.DIAMONDS, Strain.CLUBS, Strain.NOTRUMP]
    dir_order = [Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST]

    for si, strain in enumerate(strain_order):
        for di, direction in enumerate(dir_order):
            result[(strain, direction)] = table[si][di]

    return result


def dd_tricks(deal: Deal, contract: Contract) -> int:
    """Double-dummy tricks for a specific contract."""
    table = solve_deal(deal)
    return table[(contract.strain, contract.declarer)]


def par_contract(deal: Deal, vulnerability: Vulnerability) -> Optional[tuple[Contract, int]]:
    """Calculate the par contract and par score.

    Returns (optimal_contract, par_score_ns) or None if passed out is par.
    """
    if not HAS_ENDPLAY:
        raise RuntimeError("endplay not installed")

    ep_deal = _deal_to_ep(deal)
    vul_map = {
        Vulnerability.NONE: 0,
        Vulnerability.NS: 1,  # N/S vulnerable
        Vulnerability.EW: 2,  # E/W vulnerable
        Vulnerability.BOTH: 3,
    }
    # endplay par expects Vul enum
    from endplay.types import Vul as EPVul
    ep_vul = EPVul(vul_map[vulnerability])

    par_result = par(ep_deal, ep_vul, EPPlayer.north)
    # par_result gives the par score and contracts
    return par_result


def batch_solve(deals: list[Deal]) -> list[dict[tuple[Strain, Direction], int]]:
    """Solve multiple deals. Currently sequential — TODO: parallel."""
    return [solve_deal(d) for d in deals]
