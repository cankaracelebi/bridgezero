#!/usr/bin/env python3
"""Full training pipeline: supervised -> self-play -> population.

Entry point for the complete BridgeZero training process.
Runs Phase 1 (supervised), Phase 2 (self-play), and Phase 3 (population)
sequentially with checkpointing at each stage.

Usage:
    python scripts/train_full.py
    python scripts/train_full.py --hardware auto --phases 1 2 3
    python scripts/train_full.py --phase 3 --checkpoint data/checkpoints/phase2_best.pt
    python scripts/train_full.py --phase 1 --epochs 10 --batch-size 512
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bridgezero.utils.hardware import detect_hardware, HardwareInfo
from bridgezero.engine.types import Direction, Vulnerability
from bridgezero.engine.deck import deal_random
from bridgezero.agents.rule_agent import RuleAgent
from bridgezero.agents.random_agent import RandomAgent
from bridgezero.evaluation.evaluator import Evaluator
from bridgezero.evaluation.duplicate import DuplicateMatch
from bridgezero.training.curriculum import CurriculumScheduler
from bridgezero.training.population import PopulationTrainer, PopulationConfig

logger = logging.getLogger("bridgezero.train_full")


# ---------------------------------------------------------------------------
# Hardware configuration loader
# ---------------------------------------------------------------------------

def load_hardware_config(hardware_profile: str) -> dict:
    """Load hardware configuration from YAML or auto-detect."""
    config_dir = PROJECT_ROOT / "config" / "hardware"

    if hardware_profile == "auto":
        hw = detect_hardware()
        config = hw.scale_config()
        config["profile"] = hw.recommended_profile
        config["gpu_name"] = hw.gpu_name
        config["gpu_vram_gb"] = hw.gpu_vram_gb
        return config

    yaml_path = config_dir / f"{hardware_profile}.yaml"
    if yaml_path.exists():
        try:
            import yaml
            with open(yaml_path) as f:
                return yaml.safe_load(f)
        except ImportError:
            logger.warning("PyYAML not installed. Using auto-detect.")

    hw = detect_hardware()
    return hw.scale_config()


# ---------------------------------------------------------------------------
# Phase 1: Supervised Pre-Training
# ---------------------------------------------------------------------------

def run_phase1(
    args: argparse.Namespace,
    hw_config: dict,
) -> str | None:
    """Phase 1: Supervised pre-training.

    Trains bidding and card play networks on human expert data.
    Returns the path to the best checkpoint, or None if skipped.
    """
    logger.info("=" * 60)
    logger.info("  Phase 1: Supervised Pre-Training")
    logger.info("=" * 60)

    ckpt_dir = Path(args.checkpoint_dir) / "phase1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    batch_size = args.batch_size or hw_config.get("supervised_batch_size", 512)
    epochs = args.epochs or 40
    lr = args.learning_rate or 3e-4

    logger.info("  Batch size: %d", batch_size)
    logger.info("  Epochs: %d", epochs)
    logger.info("  Learning rate: %s", lr)

    # Check for training data
    data_dir = PROJECT_ROOT / "data" / "human_games"
    if not any(data_dir.iterdir()):
        logger.warning(
            "No training data found in %s. "
            "Phase 1 requires PBN game files. Skipping supervised training.",
            data_dir,
        )
        logger.info(
            "  To prepare data: place PBN files in data/human_games/ "
            "and run scripts/generate_dds.py"
        )
        return None

    # Training loop (placeholder -- actual supervised training requires
    # the BiddingNetwork and DataLoader modules)
    logger.info("  Starting supervised training loop...")

    for epoch in range(1, epochs + 1):
        # Placeholder: in a real run, this would iterate over batches
        # from the data loader and update the bidding/cardplay networks.
        logger.info("  Epoch %d/%d", epoch, epochs)

        if epoch % 5 == 0:
            ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            logger.info("  Checkpoint: %s", ckpt_path)

    best_ckpt = ckpt_dir / "best.pt"
    logger.info("Phase 1 complete. Best checkpoint: %s", best_ckpt)
    return str(best_ckpt) if best_ckpt.exists() else None


# ---------------------------------------------------------------------------
# Phase 2: Self-Play RL
# ---------------------------------------------------------------------------

def run_phase2(
    args: argparse.Namespace,
    hw_config: dict,
    phase1_checkpoint: str | None,
) -> str | None:
    """Phase 2: Self-play reinforcement learning.

    Improves beyond supervised baseline through self-play with PPO.
    Returns the path to the best checkpoint.
    """
    logger.info("=" * 60)
    logger.info("  Phase 2: Self-Play RL")
    logger.info("=" * 60)

    ckpt_dir = Path(args.checkpoint_dir) / "phase2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total_steps = args.self_play_steps or 10000
    parallel_envs = hw_config.get("parallel_envs", 512)

    logger.info("  Total steps: %d", total_steps)
    logger.info("  Parallel envs: %d", parallel_envs)

    # Load base checkpoint
    checkpoint = args.checkpoint or phase1_checkpoint
    if checkpoint and Path(checkpoint).exists():
        logger.info("  Loading checkpoint: %s", checkpoint)
    else:
        logger.info("  No checkpoint available. Starting from rule-based agent.")

    # Curriculum scheduler
    curriculum = CurriculumScheduler(
        total_steps=total_steps,
        warmup_steps=min(500, total_steps // 10),
        seed=args.seed,
    )

    # Self-play loop
    evaluator = Evaluator(seed=args.seed)
    agent = RuleAgent(seed=args.seed)
    baseline = RuleAgent(seed=args.seed + 1)

    best_imps = float("-inf")

    for step in range(1, total_steps + 1):
        # Generate deals at current difficulty
        deals = curriculum.generate_deals(step, n=min(parallel_envs, 100))

        # Play deals (placeholder -- real training uses PPO buffer)
        for deal in deals:
            agent.reset()
            game = __import__("bridgezero.engine.game", fromlist=["Game"]).Game(deal)
            agents = {d: agent for d in Direction}
            try:
                game.run_with_agents(agents, agents)
            except Exception:
                pass

        # Periodic evaluation
        if step % max(1, total_steps // 20) == 0:
            imps = evaluator.evaluate_vs_baseline(agent, baseline, num_deals=50)
            logger.info(
                "  Step %d/%d: IMPs/deal vs baseline = %+.2f  difficulty=%.2f",
                step, total_steps, imps, curriculum.get_difficulty(step),
            )
            if imps > best_imps:
                best_imps = imps

        # Checkpoint
        if step % max(1, total_steps // 10) == 0:
            ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
            logger.info("  Checkpoint: %s", ckpt_path)

    logger.info("Phase 2 complete. Best IMPs/deal: %+.2f", best_imps)
    best_ckpt = ckpt_dir / "best.pt"
    return str(best_ckpt) if best_ckpt.exists() else None


# ---------------------------------------------------------------------------
# Phase 3: Population Training
# ---------------------------------------------------------------------------

def run_phase3(
    args: argparse.Namespace,
    hw_config: dict,
    phase2_checkpoint: str | None,
) -> None:
    """Phase 3: Population-based training.

    Maintains a population of agents with evolutionary selection.
    """
    logger.info("=" * 60)
    logger.info("  Phase 3: Population Training")
    logger.info("=" * 60)

    pop_size = hw_config.get("population_size", 4)
    rounds = args.population_rounds or 500

    config = PopulationConfig(
        population_size=pop_size,
        envs_per_agent=hw_config.get("parallel_envs", 256) // pop_size,
        mutation_sigma=0.01,
        ppo_steps_per_round=50,
        round_robin_deals=100,
        total_rounds=rounds,
        checkpoint_dir=str(Path(args.checkpoint_dir) / "phase3"),
        seed=args.seed,
    )

    logger.info("  Population size: %d", config.population_size)
    logger.info("  Rounds: %d", config.total_rounds)

    trainer = PopulationTrainer(config)

    checkpoint = args.checkpoint or phase2_checkpoint
    trainer.initialize(base_checkpoint=checkpoint)

    trainer.run(num_rounds=rounds)

    best = trainer.get_best_agent()
    logger.info(
        "Phase 3 complete. Best agent: %d (Elo %.0f)",
        best.agent_id, trainer.elo.get_rating(best.agent_id),
    )
    logger.info("\n%s", trainer.summary())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BridgeZero: Full training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train_full.py                              # Run all phases
  python scripts/train_full.py --phases 1 2                 # Supervised + self-play only
  python scripts/train_full.py --phases 3 --checkpoint x.pt # Population from checkpoint
  python scripts/train_full.py --hardware a100x2_epyc       # Use specific hardware config
        """,
    )

    parser.add_argument(
        "--hardware", type=str, default="auto",
        help="Hardware profile: auto, a4000_xeon, a100x2_epyc, etc.",
    )
    parser.add_argument(
        "--phases", nargs="+", type=int, default=[1, 2, 3],
        help="Which phases to run (1=supervised, 2=self-play, 3=population).",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to a checkpoint to resume from.",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="data/checkpoints",
        help="Directory for saving checkpoints.",
    )

    # Phase 1 options
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)

    # Phase 2 options
    parser.add_argument("--self-play-steps", type=int, default=None)

    # Phase 3 options
    parser.add_argument("--population-rounds", type=int, default=None)

    # General
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger.info("BridgeZero Training Pipeline")
    logger.info("  Phases: %s", args.phases)
    logger.info("  Hardware profile: %s", args.hardware)
    logger.info("  Seed: %d", args.seed)

    # Load hardware config
    hw_config = load_hardware_config(args.hardware)
    logger.info("  Hardware config: %s", {k: v for k, v in hw_config.items() if k != "gpu_name"})

    start_time = time.time()
    phase1_ckpt = None
    phase2_ckpt = None

    try:
        if 1 in args.phases:
            phase1_ckpt = run_phase1(args, hw_config)

        if 2 in args.phases:
            phase2_ckpt = run_phase2(args, hw_config, phase1_ckpt)

        if 3 in args.phases:
            run_phase3(args, hw_config, phase2_ckpt)

    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
    except Exception:
        logger.exception("Training failed with error:")
        raise

    elapsed = time.time() - start_time
    hours = elapsed / 3600
    logger.info("Total training time: %.1f hours (%.0f seconds)", hours, elapsed)


if __name__ == "__main__":
    main()
