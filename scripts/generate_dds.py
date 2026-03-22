#!/usr/bin/env python3
"""Precompute DDS tables for training data.

Generate N random deals, solve each with endplay DDS, and save the results
for use in supervised training (trick estimator, value targets, etc.).

Usage:
    python scripts/generate_dds.py --num-deals 10000 --output data/dds_tables/dds_10k.pt
    python scripts/generate_dds.py --num-deals 100000 --workers 8

Output format (saved via torch.save):
    List of dicts, each containing:
    {
        "deal_idx": int,
        "dealer": int (Direction value),
        "vulnerability": int (Vulnerability value),
        "hands": dict[int, list[int]]   (direction -> 52-bit binary hand),
        "dd_table": dict[str, int]      ("strain,direction" -> tricks),
    }
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from bridgezero.engine.types import Direction, Strain, Vulnerability
from bridgezero.engine.deck import deal_random

logger = logging.getLogger("bridgezero.generate_dds")


def _solve_single_deal(args: tuple[int, int]) -> dict | None:
    """Solve a single deal.  Designed to run in a worker process.

    Parameters
    ----------
    args : (deal_idx, seed)

    Returns
    -------
    dict with deal info and DD table, or None on failure.
    """
    deal_idx, seed = args

    import random as rand_module
    from bridgezero.engine.types import Direction, Strain, Vulnerability
    from bridgezero.engine.deck import deal_random

    try:
        from bridgezero.engine.dds_wrapper import solve_deal, HAS_ENDPLAY
        if not HAS_ENDPLAY:
            return None
    except ImportError:
        return None

    rng = rand_module.Random(seed + deal_idx)
    dealer = Direction(deal_idx % 4)
    vul = Vulnerability(deal_idx % 4)
    deal = deal_random(dealer=dealer, vulnerability=vul, rng=rng)

    try:
        dd_table = solve_deal(deal)
    except Exception as e:
        return None

    # Serialize
    hands_bin = {}
    for d in Direction:
        hands_bin[d.value] = deal.hands[d].to_binary()

    dd_serialized = {}
    for (strain, direction), tricks in dd_table.items():
        key = f"{strain.value},{direction.value}"
        dd_serialized[key] = tricks

    return {
        "deal_idx": deal_idx,
        "dealer": dealer.value,
        "vulnerability": vul.value,
        "hands": hands_bin,
        "dd_table": dd_serialized,
    }


def _solve_fallback(deal_idx: int, seed: int) -> dict:
    """Fallback when DDS is unavailable: use HCP-based heuristic estimates."""
    import random as rand_module
    from bridgezero.engine.types import Direction, Strain, Vulnerability
    from bridgezero.engine.deck import deal_random

    rng = rand_module.Random(seed + deal_idx)
    dealer = Direction(deal_idx % 4)
    vul = Vulnerability(deal_idx % 4)
    deal = deal_random(dealer=dealer, vulnerability=vul, rng=rng)

    hands_bin = {}
    for d in Direction:
        hands_bin[d.value] = deal.hands[d].to_binary()

    # Heuristic: estimate tricks based on combined HCP
    dd_serialized = {}
    np_rng = np.random.RandomState(seed + deal_idx)
    for strain in Strain:
        for direction in Direction:
            hand = deal.hands[direction]
            partner_hand = deal.hands[direction.partner]
            combined_hcp = hand.hcp() + partner_hand.hcp()
            # Rough: 6 + (combined_hcp - 20) / 3 +/- noise
            est = 6.0 + (combined_hcp - 20) / 3.0 + np_rng.normal(0, 0.5)
            est = max(0, min(13, int(round(est))))
            key = f"{strain.value},{direction.value}"
            dd_serialized[key] = est

    return {
        "deal_idx": deal_idx,
        "dealer": dealer.value,
        "vulnerability": vul.value,
        "hands": hands_bin,
        "dd_table": dd_serialized,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate DDS tables for BridgeZero training data"
    )
    parser.add_argument("--num-deals", type=int, default=10000,
                        help="Number of random deals to generate and solve")
    parser.add_argument("--output", type=str, default="data/dds_tables/dds_results.pt",
                        help="Output file path")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers for DDS solving")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for deal generation")
    parser.add_argument("--fallback", action="store_true",
                        help="Use heuristic fallback if DDS is unavailable")
    parser.add_argument("--chunk-size", type=int, default=1000,
                        help="Save intermediate results every N deals")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Check DDS availability
    dds_available = False
    try:
        from bridgezero.engine.dds_wrapper import HAS_ENDPLAY
        dds_available = HAS_ENDPLAY
    except ImportError:
        pass

    if not dds_available:
        if args.fallback:
            logger.warning(
                "DDS (endplay) not available. Using heuristic fallback. "
                "Install endplay for accurate DDS results: pip install endplay"
            )
        else:
            logger.error(
                "DDS (endplay) not available. Install with: pip install endplay\n"
                "Or use --fallback for heuristic estimates."
            )
            sys.exit(1)

    logger.info("Generating DDS tables for %d deals (workers=%d, seed=%d)",
                args.num_deals, args.workers, args.seed)

    results: list[dict] = []
    t0 = time.time()
    failed = 0

    if dds_available and args.workers > 1:
        # Parallel DDS solving
        tasks = [(i, args.seed) for i in range(args.num_deals)]

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_solve_single_deal, t): t[0] for t in tasks}
            for future in as_completed(futures):
                deal_idx = futures[future]
                try:
                    result = future.result()
                    if result is not None:
                        results.append(result)
                    else:
                        failed += 1
                except Exception as e:
                    logger.warning("Deal %d failed: %s", deal_idx, e)
                    failed += 1

                if len(results) % args.chunk_size == 0 and len(results) > 0:
                    elapsed = time.time() - t0
                    rate = len(results) / elapsed
                    logger.info(
                        "Progress: %d/%d deals solved (%.1f deals/sec, %d failed)",
                        len(results), args.num_deals, rate, failed,
                    )
    else:
        # Sequential (single worker or fallback)
        for i in range(args.num_deals):
            if dds_available:
                result = _solve_single_deal((i, args.seed))
                if result is None:
                    if args.fallback:
                        result = _solve_fallback(i, args.seed)
                    else:
                        failed += 1
                        continue
            else:
                result = _solve_fallback(i, args.seed)

            results.append(result)

            if (i + 1) % args.chunk_size == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                logger.info(
                    "Progress: %d/%d deals (%.1f deals/sec)",
                    i + 1, args.num_deals, rate,
                )

    elapsed = time.time() - t0
    logger.info(
        "Completed: %d deals solved in %.1f seconds (%.1f deals/sec, %d failed)",
        len(results), elapsed, len(results) / max(elapsed, 0.001), failed,
    )

    # Save results
    torch.save(results, output_path)
    logger.info("Saved DDS results to %s", output_path)

    # Print summary statistics
    if results:
        all_tricks = []
        for r in results:
            for key, tricks in r["dd_table"].items():
                all_tricks.append(tricks)
        all_tricks_arr = np.array(all_tricks)
        logger.info(
            "Trick statistics: mean=%.2f, std=%.2f, min=%d, max=%d",
            all_tricks_arr.mean(), all_tricks_arr.std(),
            all_tricks_arr.min(), all_tricks_arr.max(),
        )


if __name__ == "__main__":
    main()
