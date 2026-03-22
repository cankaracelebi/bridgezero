#!/usr/bin/env python3
"""Export learned conventions to human-readable format.

Load a BridgeZero checkpoint, extract conventions from the agent's
convention registry, and generate a human-readable convention card.

Usage:
    python scripts/export_conventions.py
    python scripts/export_conventions.py --checkpoint data/checkpoints/best.pt
    python scripts/export_conventions.py --format text --output conventions.txt
    python scripts/export_conventions.py --format json --output conventions.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bridgezero.engine.types import Direction, Vulnerability, Strain, Suit, Call
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GamePhase
from bridgezero.agents.rule_agent import RuleAgent
from bridgezero.conventions.convention import Convention, HandConstraints
from bridgezero.bidding.concepts import CONVENTION_NAMES, NUM_CONVENTIONS

logger = logging.getLogger("bridgezero.export_conventions")


# ---------------------------------------------------------------------------
# Built-in SAYC convention definitions
# ---------------------------------------------------------------------------

def get_sayc_conventions() -> list[Convention]:
    """Return a list of standard SAYC conventions."""
    conventions = []

    conventions.append(Convention(
        name="stayman",
        description="Stayman: 2C response to 1NT, asking for 4-card major.",
        trigger_pattern=[
            Call.make_bid(1, Strain.NOTRUMP).index,
            None,
            Call.make_bid(2, Strain.CLUBS).index,
        ],
        bid_meanings={
            Call.make_bid(2, Strain.CLUBS).index: "Stayman: do you have a 4-card major?",
            Call.make_bid(2, Strain.DIAMONDS).index: "No 4-card major",
            Call.make_bid(2, Strain.HEARTS).index: "4+ hearts",
            Call.make_bid(2, Strain.SPADES).index: "4+ spades",
        },
        hand_constraints=HandConstraints(min_hcp=8, max_hcp=40),
        responses={
            Call.make_bid(2, Strain.DIAMONDS).index: "Deny: no 4-card major",
            Call.make_bid(2, Strain.HEARTS).index: "4+ hearts",
            Call.make_bid(2, Strain.SPADES).index: "4+ spades",
        },
        alertable=False,
        source="seeded",
        priority=10,
    ))

    conventions.append(Convention(
        name="jacoby_transfer_hearts",
        description="Jacoby Transfer: 2D over 1NT, showing 5+ hearts.",
        trigger_pattern=[
            Call.make_bid(1, Strain.NOTRUMP).index,
            None,
            Call.make_bid(2, Strain.DIAMONDS).index,
        ],
        bid_meanings={
            Call.make_bid(2, Strain.DIAMONDS).index: "Transfer to hearts (5+ hearts)",
        },
        hand_constraints=HandConstraints(
            min_length={Suit.HEARTS: 5},
        ),
        alertable=True,
        source="seeded",
        priority=10,
    ))

    conventions.append(Convention(
        name="jacoby_transfer_spades",
        description="Jacoby Transfer: 2H over 1NT, showing 5+ spades.",
        trigger_pattern=[
            Call.make_bid(1, Strain.NOTRUMP).index,
            None,
            Call.make_bid(2, Strain.HEARTS).index,
        ],
        bid_meanings={
            Call.make_bid(2, Strain.HEARTS).index: "Transfer to spades (5+ spades)",
        },
        hand_constraints=HandConstraints(
            min_length={Suit.SPADES: 5},
        ),
        alertable=True,
        source="seeded",
        priority=10,
    ))

    conventions.append(Convention(
        name="weak_two",
        description="Weak Two: opening 2D/2H/2S with 6-card suit and 5-10 HCP.",
        trigger_pattern=[],
        bid_meanings={
            Call.make_bid(2, Strain.DIAMONDS).index: "Weak two: 6+ diamonds, 5-10 HCP",
            Call.make_bid(2, Strain.HEARTS).index: "Weak two: 6+ hearts, 5-10 HCP",
            Call.make_bid(2, Strain.SPADES).index: "Weak two: 6+ spades, 5-10 HCP",
        },
        hand_constraints=HandConstraints(min_hcp=5, max_hcp=10),
        alertable=False,
        source="seeded",
        priority=5,
    ))

    conventions.append(Convention(
        name="strong_2c",
        description="Strong 2C: opening 2C with 22+ HCP (game-forcing).",
        trigger_pattern=[],
        bid_meanings={
            Call.make_bid(2, Strain.CLUBS).index: "Strong 2C: 22+ HCP, game-forcing",
        },
        hand_constraints=HandConstraints(min_hcp=22),
        alertable=True,
        source="seeded",
        priority=15,
    ))

    conventions.append(Convention(
        name="blackwood",
        description="Blackwood: 4NT asking for aces.",
        trigger_pattern=[],
        bid_meanings={
            Call.make_bid(4, Strain.NOTRUMP).index: "Blackwood: how many aces?",
            Call.make_bid(5, Strain.CLUBS).index: "0 or 4 aces",
            Call.make_bid(5, Strain.DIAMONDS).index: "1 ace",
            Call.make_bid(5, Strain.HEARTS).index: "2 aces",
            Call.make_bid(5, Strain.SPADES).index: "3 aces",
        },
        hand_constraints=HandConstraints(min_hcp=15),
        alertable=True,
        source="seeded",
        priority=10,
    ))

    conventions.append(Convention(
        name="takeout_double",
        description="Takeout double: double of opponent's suit bid at low level.",
        trigger_pattern=[],
        bid_meanings={},
        hand_constraints=HandConstraints(min_hcp=12),
        alertable=False,
        source="seeded",
        priority=5,
    ))

    return conventions


# ---------------------------------------------------------------------------
# Convention card formatting
# ---------------------------------------------------------------------------

def format_text_card(
    conventions: list[Convention],
    agent_name: str = "BridgeZero",
) -> str:
    """Generate a text-format convention card."""
    lines = [
        "=" * 70,
        f"  CONVENTION CARD: {agent_name}",
        "=" * 70,
        "",
    ]

    # Group by source
    seeded = [c for c in conventions if c.source == "seeded"]
    emergent = [c for c in conventions if c.source == "emergent"]

    if seeded:
        lines.append("STANDARD CONVENTIONS (SAYC-based):")
        lines.append("-" * 50)
        for conv in seeded:
            lines.append(f"\n  {conv.name.upper()}")
            lines.append(f"    {conv.description}")
            if conv.hand_constraints.describe() != "no constraints":
                lines.append(f"    Requirements: {conv.hand_constraints.describe()}")
            if conv.bid_meanings:
                lines.append("    Bid meanings:")
                for bid_idx, meaning in sorted(conv.bid_meanings.items()):
                    call = Call.from_index(bid_idx)
                    lines.append(f"      {call!r}: {meaning}")
            if conv.alertable:
                lines.append("    [ALERT]")
        lines.append("")

    if emergent:
        lines.append("EMERGENT CONVENTIONS (discovered through self-play):")
        lines.append("-" * 50)
        for conv in emergent:
            lines.append(f"\n  {conv.name.upper()}")
            lines.append(f"    {conv.description}")
            if conv.hand_constraints.describe() != "no constraints":
                lines.append(f"    Requirements: {conv.hand_constraints.describe()}")
            if conv.bid_meanings:
                lines.append("    Bid meanings:")
                for bid_idx, meaning in sorted(conv.bid_meanings.items()):
                    call = Call.from_index(bid_idx)
                    lines.append(f"      {call!r}: {meaning}")
            if conv.alertable:
                lines.append("    [ALERT]")
        lines.append("")

    # Summary
    lines.append("=" * 70)
    lines.append(f"  Total conventions: {len(conventions)}")
    lines.append(f"  Seeded: {len(seeded)}, Emergent: {len(emergent)}")
    lines.append(f"  Alertable: {sum(1 for c in conventions if c.alertable)}")
    lines.append("=" * 70)

    return "\n".join(lines)


def format_json_card(
    conventions: list[Convention],
    agent_name: str = "BridgeZero",
) -> str:
    """Generate a JSON-format convention card."""
    data = {
        "agent": agent_name,
        "total_conventions": len(conventions),
        "conventions": [],
    }

    for conv in conventions:
        entry = {
            "name": conv.name,
            "description": conv.description,
            "source": conv.source,
            "alertable": conv.alertable,
            "priority": conv.priority,
            "constraints": conv.hand_constraints.describe(),
            "bid_meanings": {
                repr(Call.from_index(idx)): meaning
                for idx, meaning in conv.bid_meanings.items()
            },
            "responses": {
                repr(Call.from_index(idx)): meaning
                for idx, meaning in conv.responses.items()
            },
        }
        data["conventions"].append(entry)

    return json.dumps(data, indent=2)


# ---------------------------------------------------------------------------
# Convention mining from agent play
# ---------------------------------------------------------------------------

def mine_agent_conventions(
    agent,
    num_deals: int = 1000,
    seed: int = 42,
) -> dict[str, dict]:
    """Observe an agent playing and identify bidding patterns.

    Returns a dict of pattern_key -> {count, hands, bids} for frequent
    bidding sequences.
    """
    import random
    rng = random.Random(seed)
    patterns: dict[str, dict] = {}

    for i in range(num_deals):
        deal = deal_random(
            dealer=Direction(i % 4),
            vulnerability=Vulnerability(i % 4),
            rng=rng,
        )
        agent.reset()
        game = Game(deal)

        while game.phase == GamePhase.BIDDING:
            player = game.current_player
            hand = deal.hands[player]
            auction = game.auction

            bid = agent.select_bid(
                hand_idx=player.value,
                auction=auction,
                deal=deal,
            )

            if bid.is_bid:
                # Key: last 3 calls + current bid
                recent = auction.call_history()[-3:]
                key = ",".join(str(c) for c in recent) + f"->{bid.index}"

                if key not in patterns:
                    patterns[key] = {"count": 0, "hcp_sum": 0, "hcp_min": 40, "hcp_max": 0}

                p = patterns[key]
                hcp = hand.hcp()
                p["count"] += 1
                p["hcp_sum"] += hcp
                p["hcp_min"] = min(p["hcp_min"], hcp)
                p["hcp_max"] = max(p["hcp_max"], hcp)

            game.make_call(bid)

    # Filter to frequent patterns
    frequent = {
        k: v for k, v in patterns.items()
        if v["count"] >= 10
    }

    # Add averages
    for k, v in frequent.items():
        v["hcp_avg"] = v["hcp_sum"] / v["count"]

    return frequent


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export BridgeZero conventions to human-readable format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/export_conventions.py                          # Print to stdout
  python scripts/export_conventions.py --format text -o card.txt
  python scripts/export_conventions.py --format json -o card.json
  python scripts/export_conventions.py --mine --num-deals 2000  # Mine from play
        """,
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to agent checkpoint.",
    )
    parser.add_argument(
        "--format", type=str, default="text",
        choices=["text", "json"],
        help="Output format (default: text).",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output file path (default: stdout).",
    )
    parser.add_argument(
        "--mine", action="store_true",
        help="Mine conventions from agent play (observe bidding patterns).",
    )
    parser.add_argument(
        "--num-deals", type=int, default=1000,
        help="Number of deals for mining (with --mine).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Get conventions
    conventions = get_sayc_conventions()
    agent_name = "BridgeZero"

    if args.checkpoint:
        logger.info("Loading checkpoint: %s", args.checkpoint)
        # Placeholder: load conventions from checkpoint
        logger.warning("Checkpoint loading not yet implemented. Using SAYC defaults.")

    # Format
    if args.format == "text":
        output = format_text_card(conventions, agent_name)
    else:
        output = format_json_card(conventions, agent_name)

    # Mine additional patterns if requested
    if args.mine:
        logger.info("Mining bidding patterns from %d deals...", args.num_deals)
        agent = RuleAgent(seed=args.seed)
        patterns = mine_agent_conventions(agent, args.num_deals, args.seed)

        if args.format == "text":
            output += "\n\nMINED BIDDING PATTERNS:\n"
            output += "-" * 50 + "\n"
            for key, info in sorted(patterns.items(), key=lambda x: -x[1]["count"]):
                output += (
                    f"  {key}: count={info['count']}, "
                    f"HCP avg={info['hcp_avg']:.1f} "
                    f"(range {info['hcp_min']}-{info['hcp_max']})\n"
                )
        else:
            # Append to JSON
            data = json.loads(output)
            data["mined_patterns"] = patterns
            output = json.dumps(data, indent=2)

    # Output
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(output)
        logger.info("Conventions exported to: %s", output_path)
    else:
        print(output)


if __name__ == "__main__":
    main()
