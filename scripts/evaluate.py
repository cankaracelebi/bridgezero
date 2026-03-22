#!/usr/bin/env python3
"""Run evaluation against baselines and benchmarks.

Load a BridgeZero checkpoint (or use the built-in agents) and run a
comprehensive evaluation suite.  Prints a formatted results table.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint data/checkpoints/best.pt
    python scripts/evaluate.py --num-deals 500 --benchmark
    python scripts/evaluate.py --agent rule --baseline random --num-deals 200
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bridgezero.agents.base import Agent
from bridgezero.agents.random_agent import RandomAgent
from bridgezero.agents.rule_agent import RuleAgent
from bridgezero.evaluation.evaluator import Evaluator
from bridgezero.evaluation.duplicate import DuplicateMatch
from bridgezero.evaluation.elo_tracker import EloTracker
from bridgezero.evaluation.wbridge5_bench import WBridge5Benchmark

logger = logging.getLogger("bridgezero.evaluate")


# ---------------------------------------------------------------------------
# Agent loading
# ---------------------------------------------------------------------------

def load_agent(name: str, seed: int = 42, checkpoint: str | None = None) -> Agent:
    """Load an agent by name or from a checkpoint.

    Supported names: 'random', 'rule', 'checkpoint' (requires --checkpoint).
    """
    if name == "random":
        return RandomAgent(seed=seed)
    elif name == "rule":
        return RuleAgent(seed=seed)
    elif name == "checkpoint" and checkpoint is not None:
        logger.info("Loading agent from checkpoint: %s", checkpoint)
        # Placeholder: in a full implementation, this would load the neural
        # network agent from the checkpoint.  For now, fall back to RuleAgent.
        logger.warning("Neural agent loading not yet implemented. Using RuleAgent.")
        return RuleAgent(seed=seed)
    else:
        logger.warning("Unknown agent '%s'. Using RuleAgent.", name)
        return RuleAgent(seed=seed)


# ---------------------------------------------------------------------------
# Evaluation routines
# ---------------------------------------------------------------------------

def run_duplicate_eval(
    agent: Agent,
    baseline: Agent,
    num_deals: int,
    seed: int,
    agent_name: str,
    baseline_name: str,
) -> None:
    """Run a duplicate match evaluation."""
    evaluator = Evaluator(seed=seed)
    result = evaluator.evaluate_duplicate(
        agent, baseline, num_deals,
        agent_a_name=agent_name,
        agent_b_name=baseline_name,
    )
    print(result.summary())


def run_round_robin(
    agents: dict[str, Agent],
    num_deals: int,
    seed: int,
) -> None:
    """Run a round-robin tournament between multiple agents."""
    names = list(agents.keys())
    elo = EloTracker()
    for name in names:
        elo.register(names.index(name))

    dup = DuplicateMatch()

    print("\n" + "=" * 60)
    print("  Round-Robin Tournament")
    print("=" * 60)
    print(f"  Agents: {', '.join(names)}")
    print(f"  Deals per match: {num_deals}")
    print()

    import random
    rng = random.Random(seed)
    from bridgezero.engine.types import Direction, Vulnerability
    from bridgezero.engine.deck import deal_random

    deals = [
        deal_random(
            dealer=Direction(i % 4),
            vulnerability=Vulnerability(i % 4),
            rng=rng,
        )
        for i in range(num_deals)
    ]

    match_results: list[tuple[str, str, float]] = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name_a, name_b = names[i], names[j]
            agent_a, agent_b = agents[name_a], agents[name_b]

            result = dup.run(deals, agent_a, agent_b)

            imps = result.imps_per_deal
            match_results.append((name_a, name_b, imps))

            if result.total_imps_a > 0:
                elo.update(i, j)
            elif result.total_imps_a < 0:
                elo.update(j, i)
            else:
                elo.update(i, j, drawn=True)

            print(f"  {name_a} vs {name_b}: {result.total_imps_a:+d} IMPs ({imps:+.2f}/deal)")

    # Print Elo rankings
    print("\n  Final Elo Rankings:")
    print(f"  {'Rank':<6}{'Agent':<20}{'Elo':<10}")
    print("  " + "-" * 36)
    rankings = elo.get_rankings()
    for rank, (aid, rating) in enumerate(rankings, 1):
        name = names[aid]
        print(f"  {rank:<6}{name:<20}{rating:<10.1f}")

    print("=" * 60)


def run_wbridge5_benchmark(
    agent: Agent,
    num_deals: int,
    seed: int,
) -> None:
    """Run WBridge5 benchmark."""
    bench = WBridge5Benchmark(seed=seed)
    result = bench.run_benchmark(agent, num_deals=num_deals)
    print(result.summary())


def run_card_play_eval(
    agent: Agent,
    num_deals: int,
    seed: int,
) -> None:
    """Run card play evaluation vs DDS."""
    evaluator = Evaluator(seed=seed)

    import random
    rng = random.Random(seed)
    from bridgezero.engine.deck import deal_random
    from bridgezero.engine.types import Direction, Vulnerability

    deals = [
        deal_random(
            dealer=Direction(i % 4),
            vulnerability=Vulnerability(i % 4),
            rng=rng,
        )
        for i in range(num_deals)
    ]

    result = evaluator.evaluate_card_play(agent, deals)
    print(result.summary())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BridgeZero Evaluation Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/evaluate.py                               # Rule vs Random, 200 deals
  python scripts/evaluate.py --agent rule --baseline random # Explicit agents
  python scripts/evaluate.py --round-robin                  # All agents tournament
  python scripts/evaluate.py --benchmark --num-deals 1000   # WBridge5 benchmark
  python scripts/evaluate.py --card-play --num-deals 50     # Card play vs DDS
        """,
    )

    parser.add_argument(
        "--agent", type=str, default="rule",
        choices=["random", "rule", "checkpoint"],
        help="Agent to evaluate.",
    )
    parser.add_argument(
        "--baseline", type=str, default="random",
        choices=["random", "rule", "checkpoint"],
        help="Baseline agent to compare against.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to agent checkpoint (for --agent checkpoint).",
    )
    parser.add_argument(
        "--num-deals", type=int, default=200,
        help="Number of deals per evaluation.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed.",
    )

    # Evaluation modes
    parser.add_argument(
        "--round-robin", action="store_true",
        help="Run round-robin between all built-in agents.",
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run WBridge5 benchmark (falls back to rule-based).",
    )
    parser.add_argument(
        "--card-play", action="store_true",
        help="Evaluate card play quality vs DDS.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run all evaluation modes.",
    )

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

    print()
    print("=" * 60)
    print("  BridgeZero Evaluation Suite")
    print("=" * 60)
    print(f"  Deals: {args.num_deals}")
    print(f"  Seed:  {args.seed}")
    print()

    start_time = time.time()

    if args.all or args.round_robin:
        agents = {
            "RuleAgent": RuleAgent(seed=args.seed),
            "RandomAgent": RandomAgent(seed=args.seed + 1),
            "RuleAgent(2)": RuleAgent(seed=args.seed + 2),
        }
        run_round_robin(agents, args.num_deals, args.seed)
        print()

    if args.all or args.benchmark:
        agent = load_agent(args.agent, args.seed, args.checkpoint)
        run_wbridge5_benchmark(agent, args.num_deals, args.seed)
        print()

    if args.all or args.card_play:
        agent = load_agent(args.agent, args.seed, args.checkpoint)
        run_card_play_eval(agent, min(args.num_deals, 50), args.seed)
        print()

    if not (args.round_robin or args.benchmark or args.card_play or args.all):
        # Default: duplicate match
        agent = load_agent(args.agent, args.seed, args.checkpoint)
        baseline = load_agent(args.baseline, args.seed + 100)
        agent_name = args.agent.capitalize()
        baseline_name = args.baseline.capitalize()
        run_duplicate_eval(
            agent, baseline, args.num_deals, args.seed,
            agent_name, baseline_name,
        )

    elapsed = time.time() - start_time
    print(f"\nEvaluation completed in {elapsed:.1f} seconds.")


if __name__ == "__main__":
    main()
