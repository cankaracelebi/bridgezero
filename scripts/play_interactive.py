#!/usr/bin/env python3
"""Interactive play session: human vs BridgeZero.

Terminal-based interface where the human plays one seat and BridgeZero
controls the other three.  Shows the human's hand, the auction, and
explanations for BridgeZero's bids.

Usage:
    python scripts/play_interactive.py
    python scripts/play_interactive.py --seat south --deals 10
    python scripts/play_interactive.py --agent rule --seed 42
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bridgezero.engine.types import (
    Call,
    CallType,
    Card,
    Deal,
    Direction,
    GamePhase,
    Hand,
    Rank,
    Strain,
    Suit,
    Vulnerability,
    PASS,
    DOUBLE,
    REDOUBLE,
    NUM_CALLS,
)
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GameResult
from bridgezero.engine.auction import Auction
from bridgezero.engine.trick import PlayState
from bridgezero.agents.base import Agent
from bridgezero.agents.rule_agent import RuleAgent
from bridgezero.agents.random_agent import RandomAgent

logger = logging.getLogger("bridgezero.interactive")


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

SUIT_SYMBOLS = {Suit.SPADES: "S", Suit.HEARTS: "H", Suit.DIAMONDS: "D", Suit.CLUBS: "C"}
STRAIN_SYMBOLS = {
    Strain.CLUBS: "C", Strain.DIAMONDS: "D",
    Strain.HEARTS: "H", Strain.SPADES: "S",
    Strain.NOTRUMP: "NT",
}
DIR_NAMES = {
    Direction.NORTH: "North", Direction.EAST: "East",
    Direction.SOUTH: "South", Direction.WEST: "West",
}
VUL_NAMES = {
    Vulnerability.NONE: "None", Vulnerability.NS: "N-S",
    Vulnerability.EW: "E-W", Vulnerability.BOTH: "Both",
}


def format_hand(hand: Hand) -> str:
    """Format a hand for display."""
    lines = []
    for suit in [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]:
        cards = hand.cards_in_suit(suit)
        ranks = "".join(c.rank.symbol for c in cards) if cards else "-"
        lines.append(f"  {suit.symbol} {ranks}")
    return "\n".join(lines)


def format_hand_inline(hand: Hand) -> str:
    """Format a hand in one line."""
    parts = []
    for suit in [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]:
        cards = hand.cards_in_suit(suit)
        ranks = "".join(c.rank.symbol for c in cards) if cards else "-"
        parts.append(f"{suit.symbol}{ranks}")
    return " ".join(parts)


def format_call(call: Call) -> str:
    """Format a call for display."""
    if call.is_pass:
        return "Pass"
    if call.is_double:
        return "X"
    if call.is_redouble:
        return "XX"
    return f"{call.level}{STRAIN_SYMBOLS[call.strain]}"


def format_auction(auction: Auction) -> str:
    """Format the auction as a table."""
    header = f"{'N':^8}{'E':^8}{'S':^8}{'W':^8}"
    divider = "-" * 32

    # Pad with empty cells before dealer
    dealer_pos = auction.dealer.value
    cells = [""] * dealer_pos

    for _, call in auction.calls:
        cells.append(format_call(call))

    lines = [header, divider]
    for i in range(0, len(cells), 4):
        row = cells[i:i + 4]
        while len(row) < 4:
            row.append("")
        lines.append(f"{row[0]:^8}{row[1]:^8}{row[2]:^8}{row[3]:^8}")

    return "\n".join(lines)


def format_trick(trick_cards: list[tuple[Direction, Card]]) -> str:
    """Format a trick for display."""
    parts = []
    for d, c in trick_cards:
        parts.append(f"{DIR_NAMES[d][0]}:{c.rank.symbol}{c.suit.symbol}")
    return "  ".join(parts)


def clear_screen() -> None:
    """Clear terminal (works on most terminals)."""
    print("\033[H\033[J", end="")


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def parse_bid_input(text: str, legal_calls: list[Call]) -> Optional[Call]:
    """Parse a user's bid input. Returns None if invalid."""
    text = text.strip().upper()

    if text in ("P", "PASS"):
        return PASS
    if text in ("X", "D", "DBL", "DOUBLE"):
        return DOUBLE if DOUBLE in legal_calls else None
    if text in ("XX", "R", "RDBL", "REDOUBLE"):
        return REDOUBLE if REDOUBLE in legal_calls else None

    # Level + strain: e.g. "1C", "3NT", "7S", "1H"
    if len(text) < 2:
        return None

    try:
        level = int(text[0])
    except ValueError:
        return None

    strain_str = text[1:]
    strain_map = {"C": Strain.CLUBS, "D": Strain.DIAMONDS, "H": Strain.HEARTS,
                  "S": Strain.SPADES, "NT": Strain.NOTRUMP, "N": Strain.NOTRUMP}
    strain = strain_map.get(strain_str)
    if strain is None:
        return None

    call = Call.make_bid(level, strain)
    if call in legal_calls:
        return call
    return None


def parse_card_input(text: str, legal_cards: list[Card]) -> Optional[Card]:
    """Parse a card input like '2C', 'AS', 'TH'. Returns None if invalid."""
    text = text.strip().upper()
    if len(text) < 2:
        return None

    rank_map = {c: Rank(i) for i, c in enumerate("23456789TJQKA")}
    suit_map = {"C": Suit.CLUBS, "D": Suit.DIAMONDS, "H": Suit.HEARTS, "S": Suit.SPADES}

    rank_ch = text[0]
    suit_ch = text[-1]

    if rank_ch not in rank_map or suit_ch not in suit_map:
        return None

    card = Card(suit_map[suit_ch], rank_map[rank_ch])
    if card in legal_cards:
        return card
    return None


# ---------------------------------------------------------------------------
# Game loop
# ---------------------------------------------------------------------------

def explain_bot_bid(call: Call, hand: Hand) -> str:
    """Generate a simple explanation for a bot's bid."""
    hcp = hand.hcp()
    dist = hand.distribution()

    if call.is_pass:
        if hcp < 12:
            return f"  (Pass: {hcp} HCP, not enough to open)"
        return f"  (Pass: no suitable bid)"

    if call.is_double:
        return f"  (Double: penalty or takeout)"
    if call.is_redouble:
        return f"  (Redouble: strong hand)"

    level = call.level
    strain = call.strain

    parts = [f"{hcp} HCP"]

    if strain == Strain.NOTRUMP:
        parts.append("balanced hand")
    elif strain is not None:
        suit = Suit(strain.value)
        length = hand.suit_length(suit)
        parts.append(f"{length} {suit.symbol}")

    return f"  ({', '.join(parts)})"


def play_one_deal(
    deal: Deal,
    human_seat: Direction,
    bot_agent: Agent,
    deal_num: int,
    show_all_hands: bool = False,
) -> GameResult:
    """Play a single deal interactively."""
    clear_screen()
    game = Game(deal)

    print(f"\n{'=' * 50}")
    print(f"  Deal #{deal_num}")
    print(f"  Dealer: {DIR_NAMES[deal.dealer]}   Vulnerability: {VUL_NAMES[deal.vulnerability]}")
    print(f"  You are: {DIR_NAMES[human_seat]}")
    print(f"{'=' * 50}")

    print(f"\nYour hand ({DIR_NAMES[human_seat]}):")
    print(format_hand(deal.hands[human_seat]))
    print(f"  HCP: {deal.hands[human_seat].hcp()}")
    print()

    if show_all_hands:
        print("--- All hands (debug mode) ---")
        for d in Direction:
            if d != human_seat:
                print(f"  {DIR_NAMES[d]}: {format_hand_inline(deal.hands[d])}")
        print()

    # ---- Bidding ----
    print("--- Bidding ---")
    while game.phase == GamePhase.BIDDING:
        player = game.current_player

        if player == human_seat:
            # Human bids
            legal = game.auction.legal_calls()
            print(f"\n  Auction so far:")
            print(f"  {format_auction(game.auction)}")
            print(f"\n  Your turn to bid.")
            print(f"  Legal: {', '.join(format_call(c) for c in legal)}")

            while True:
                raw = input("  Your bid> ").strip()
                if raw.lower() in ("q", "quit", "exit"):
                    print("Goodbye!")
                    sys.exit(0)
                if raw.lower() == "help":
                    print("  Enter a bid like: P (pass), 1C, 2NT, X (double), XX (redouble)")
                    continue
                call = parse_bid_input(raw, legal)
                if call is not None:
                    break
                print(f"  Invalid bid. Try: {', '.join(format_call(c) for c in legal[:8])}...")

            game.make_call(call)
        else:
            # Bot bids
            bot_agent.reset()
            call = bot_agent.select_bid(
                hand_idx=player.value,
                auction=game.auction,
                deal=deal,
            )
            game.make_call(call)
            explanation = explain_bot_bid(call, deal.hands[player])
            print(f"  {DIR_NAMES[player]}: {format_call(call)}{explanation}")

    # Check for passed-out
    result = None
    if game.phase == GamePhase.COMPLETE:
        result = game.result()
        if result.is_passed_out:
            print("\n  All passed. No contract.")
            return result

    # ---- Card Play ----
    assert game.play_state is not None
    contract = game.play_state.contract
    print(f"\n--- Card Play ---")
    print(f"  Contract: {contract!r}")
    print(f"  Opening leader: {DIR_NAMES[contract.declarer.lho]}")

    dummy = game.play_state.dummy
    # Show dummy once first trick lead is made
    dummy_shown = False

    while game.phase == GamePhase.PLAYING:
        ps = game.play_state
        assert ps is not None

        player = ps.current_player
        acting = ps.acting_player

        # Show dummy after opening lead
        if not dummy_shown and ps.tricks_played >= 0 and len(ps.current_trick.cards) >= 1:
            print(f"\n  Dummy ({DIR_NAMES[dummy]}):")
            print(format_hand(ps.hands[dummy]))
            dummy_shown = True

        # Show current trick
        if ps.current_trick.cards:
            print(f"\n  Current trick: {format_trick(ps.current_trick.cards)}")
        else:
            print(f"\n  New trick (lead by {DIR_NAMES[player]})")

        # Show score
        print(f"  Tricks: NS={ps.ns_tricks_won} EW={ps.ew_tricks_won}")

        if acting == human_seat:
            # Human plays
            if player == dummy and acting == human_seat:
                # Declarer playing from dummy
                print(f"  Play from dummy ({DIR_NAMES[dummy]}):")
                print(f"  {format_hand_inline(ps.hands[dummy])}")
            else:
                print(f"  Your hand: {format_hand_inline(ps.hands[player])}")

            legal = ps.legal_cards()
            legal_str = ", ".join(f"{c.rank.symbol}{SUIT_SYMBOLS[c.suit]}" for c in legal)
            print(f"  Legal cards: {legal_str}")

            while True:
                raw = input("  Your card> ").strip()
                if raw.lower() in ("q", "quit", "exit"):
                    print("Goodbye!")
                    sys.exit(0)
                if raw.lower() == "help":
                    print("  Enter a card like: 2C, AS, TH, KD")
                    continue
                card = parse_card_input(raw, legal)
                if card is not None:
                    break
                print(f"  Invalid card. Legal: {legal_str}")

            game.play_card(card)
            print(f"  You played: {card.rank.symbol}{card.suit.symbol}")
        else:
            # Bot plays
            bot_agent.reset()
            card = bot_agent.select_card(ps, deal)
            game.play_card(card)
            print(f"  {DIR_NAMES[player]}: {card.rank.symbol}{card.suit.symbol}")

    # ---- Result ----
    result = game.result()
    print(f"\n{'=' * 50}")
    print(f"  Result")
    print(f"{'=' * 50}")
    if result.contract is not None:
        tricks = result.declarer_tricks
        needed = result.contract.tricks_needed
        if tricks >= needed:
            print(f"  {result.contract!r} MADE with {tricks} tricks (+{tricks - needed})")
        else:
            print(f"  {result.contract!r} DOWN {needed - tricks} ({tricks} tricks)")
        print(f"  NS score: {result.ns_score:+d}")
    print(f"{'=' * 50}")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BridgeZero Interactive Play",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Play bridge against BridgeZero in the terminal.
You control one seat; BridgeZero plays the other three.

Controls:
  Bidding: P (pass), 1C, 2NT, X (double), XX (redouble)
  Card play: 2C, AS, TH, KD (rank then suit)
  quit/q: exit the game
  help: show available actions
        """,
    )
    parser.add_argument(
        "--seat", type=str, default="south",
        choices=["north", "south", "east", "west"],
        help="Which seat the human plays (default: south).",
    )
    parser.add_argument(
        "--deals", type=int, default=0,
        help="Number of deals to play (0 = unlimited).",
    )
    parser.add_argument(
        "--agent", type=str, default="rule",
        choices=["rule", "random"],
        help="BridgeZero agent type (default: rule).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for deal generation.",
    )
    parser.add_argument(
        "--show-all-hands", action="store_true",
        help="Show all hands (debug/learning mode).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(level=logging.WARNING)

    seat_map = {
        "north": Direction.NORTH, "east": Direction.EAST,
        "south": Direction.SOUTH, "west": Direction.WEST,
    }
    human_seat = seat_map[args.seat]

    if args.agent == "random":
        bot = RandomAgent(seed=args.seed)
    else:
        bot = RuleAgent(seed=args.seed)

    rng = random.Random(args.seed)

    print("\n" + "=" * 50)
    print("  BridgeZero Interactive Play")
    print("=" * 50)
    print(f"  You are: {DIR_NAMES[human_seat]}")
    print(f"  Bot: {args.agent}")
    print(f"  Type 'help' for commands, 'quit' to exit.")
    print("=" * 50)

    deal_num = 0
    total_ns_score = 0
    vul_cycle = [Vulnerability.NONE, Vulnerability.NS, Vulnerability.EW, Vulnerability.BOTH]

    while True:
        deal_num += 1
        if args.deals > 0 and deal_num > args.deals:
            break

        dealer = Direction((deal_num - 1) % 4)
        vul = vul_cycle[(deal_num - 1) % 4]
        deal = deal_random(dealer=dealer, vulnerability=vul, rng=rng)

        try:
            result = play_one_deal(
                deal, human_seat, bot, deal_num,
                show_all_hands=args.show_all_hands,
            )
            total_ns_score += result.ns_score
        except (KeyboardInterrupt, EOFError):
            break

        print(f"\n  Running NS score: {total_ns_score:+d} after {deal_num} deals")

        if args.deals == 0:
            try:
                cont = input("\n  Press Enter for next deal (q to quit)... ")
                if cont.strip().lower() in ("q", "quit", "exit"):
                    break
            except (KeyboardInterrupt, EOFError):
                break

    print(f"\n{'=' * 50}")
    print(f"  Session Complete")
    print(f"  Deals played: {deal_num}")
    print(f"  Total NS score: {total_ns_score:+d}")
    if deal_num > 0:
        print(f"  Average NS score: {total_ns_score / deal_num:+.0f} per deal")
    print(f"{'=' * 50}")
    print("Thanks for playing!")


if __name__ == "__main__":
    main()
