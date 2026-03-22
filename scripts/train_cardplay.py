#!/usr/bin/env python3
"""Entry point for card play supervised pre-training.

Usage:
    python scripts/train_cardplay.py
    python scripts/train_cardplay.py --hardware a4000_xeon --epochs 20 --batch-size 2048
    python scripts/train_cardplay.py --num-deals 20000 --wandb

Generates synthetic card play data from random deals + RuleAgent (or loads
pre-generated data), then trains the declarer network, defense network,
and trick estimator.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bridgezero.engine.state import PLAY_OBS_DIM
from bridgezero.cardplay.declarer_net import DeclarerNetwork
from bridgezero.cardplay.defense_net import DefenseNetwork
from bridgezero.cardplay.trick_estimator import TrickEstimator
from bridgezero.training.data_loader import (
    SyntheticBiddingGenerator,
    create_cardplay_dataloaders,
    create_trick_estimator_dataloaders,
    save_samples,
    load_samples,
)
from bridgezero.training.supervised import (
    CardPlayTrainer,
    CardPlayTrainerConfig,
    TrickEstimatorTrainer,
    TrickEstimatorTrainerConfig,
)
from bridgezero.utils.hardware import detect_hardware

logger = logging.getLogger("bridgezero.train_cardplay")


def load_hardware_config(profile: str) -> dict:
    """Load training config from hardware YAML profile."""
    config_path = PROJECT_ROOT / "config" / "hardware" / f"{profile}.yaml"
    if not config_path.exists():
        logger.warning("Config file %s not found, using defaults", config_path)
        return {}

    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    except ImportError:
        try:
            from omegaconf import OmegaConf
            cfg = OmegaConf.load(config_path)
            return OmegaConf.to_container(cfg, resolve=True)
        except ImportError:
            logger.warning("Neither pyyaml nor omegaconf available, using defaults")
            return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="BridgeZero card play supervised pre-training")
    parser.add_argument("--hardware", type=str, default="auto",
                        help="Hardware profile name (e.g., a4000_xeon, a100x2_epyc, auto)")
    parser.add_argument("--num-deals", type=int, default=5000,
                        help="Number of synthetic deals for card play training")
    parser.add_argument("--num-trick-deals", type=int, default=10000,
                        help="Number of deals for trick estimator training")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of card play training epochs (overrides config)")
    parser.add_argument("--trick-epochs", type=int, default=None,
                        help="Number of trick estimator training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Card play batch size (overrides config)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (overrides config)")
    parser.add_argument("--hidden-dim", type=int, default=1024,
                        help="Hidden dimension for card play networks")
    parser.add_argument("--num-residual", type=int, default=3,
                        help="Number of residual blocks")
    parser.add_argument("--wandb", action="store_true",
                        help="Enable Weights & Biases logging")
    parser.add_argument("--cardplay-data-path", type=str, default=None,
                        help="Path to pre-generated card play data")
    parser.add_argument("--trick-data-path", type=str, default=None,
                        help="Path to pre-generated trick estimator data")
    parser.add_argument("--save-data", type=str, default=None,
                        help="Directory to save generated data")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/cardplay",
                        help="Directory for saving checkpoints")
    parser.add_argument("--skip-cardplay", action="store_true",
                        help="Skip card play training (only train trick estimator)")
    parser.add_argument("--skip-trick-estimator", action="store_true",
                        help="Skip trick estimator training")
    parser.add_argument("--use-dds", action="store_true",
                        help="Use DDS for trick estimator labels (requires endplay)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="DataLoader workers")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Hardware detection
    hw_info = detect_hardware()
    logger.info(
        "Hardware: GPU=%s (%.1f GB) x%d, CPU=%s (%d cores)",
        hw_info.gpu_name, hw_info.gpu_vram_gb, hw_info.gpu_count,
        hw_info.cpu_name, hw_info.cpu_cores,
    )

    profile = args.hardware
    if profile == "auto":
        profile = hw_info.recommended_profile
    hw_config = load_hardware_config(profile)
    phase1_cfg = hw_config.get("phase1_supervised", {}).get("cardplay", {})
    logger.info("Using hardware profile: %s", profile)

    # Resolve hyperparameters
    batch_size = args.batch_size or phase1_cfg.get("batch_size", 2048)
    epochs = args.epochs or phase1_cfg.get("epochs", 20)
    trick_epochs = args.trick_epochs or phase1_cfg.get("epochs", 20)
    lr = args.lr or phase1_cfg.get("learning_rate", 1e-3)
    num_workers = args.num_workers or phase1_cfg.get("num_workers", 4)
    use_bf16 = hw_config.get("precision", "bf16") == "bf16"

    logger.info(
        "Config: batch_size=%d, epochs=%d, trick_epochs=%d, lr=%.1e, bf16=%s",
        batch_size, epochs, trick_epochs, lr, use_bf16,
    )

    torch.manual_seed(args.seed)
    generator = SyntheticBiddingGenerator(seed=args.seed)

    # =====================================================================
    # Part 1: Card Play Training (Declarer + Defense)
    # =====================================================================

    if not args.skip_cardplay:
        logger.info("=" * 60)
        logger.info("  Card Play Training (Declarer + Defense Networks)")
        logger.info("=" * 60)

        if args.cardplay_data_path and Path(args.cardplay_data_path).exists():
            logger.info("Loading card play data from %s", args.cardplay_data_path)
            cp_samples = load_samples(Path(args.cardplay_data_path))
        else:
            logger.info("Generating %d card play deals...", args.num_deals)
            cp_samples = generator.generate_cardplay_samples(args.num_deals)
            logger.info("Generated %d card play samples", len(cp_samples))

            if args.save_data:
                save_dir = Path(args.save_data)
                save_samples(cp_samples, save_dir / "cardplay_samples.pt")

        train_loader, val_loader = create_cardplay_dataloaders(
            cp_samples,
            batch_size=batch_size,
            val_fraction=0.1,
            num_workers=num_workers,
            seed=args.seed,
        )
        logger.info("Card play DataLoaders: train=%d, val=%d batches",
                     len(train_loader), len(val_loader))

        # Build models
        declarer_net = DeclarerNetwork(
            obs_dim=PLAY_OBS_DIM,
            hidden_dim=args.hidden_dim,
            num_residual_blocks=args.num_residual,
        )
        defense_net = DefenseNetwork(
            obs_dim=PLAY_OBS_DIM,
            hidden_dim=args.hidden_dim,
            num_residual_blocks=args.num_residual,
        )

        d_params = sum(p.numel() for p in declarer_net.parameters())
        f_params = sum(p.numel() for p in defense_net.parameters())
        logger.info("Declarer net: %d params (%.2f M)", d_params, d_params / 1e6)
        logger.info("Defense net:  %d params (%.2f M)", f_params, f_params / 1e6)

        cp_trainer = CardPlayTrainer(
            declarer_net=declarer_net,
            defense_net=defense_net,
            config=CardPlayTrainerConfig(
                lr=lr,
                epochs=epochs,
                use_bf16=use_bf16,
                checkpoint_dir=str(Path(args.checkpoint_dir) / "cardplay"),
                log_wandb=args.wandb,
                wandb_run_name=f"cardplay_supervised_{profile}",
            ),
        )

        cp_history = cp_trainer.train(train_loader, val_loader)

        final_decl = cp_history["train_decl_acc"][-1] if cp_history["train_decl_acc"] else 0.0
        final_def = cp_history["train_def_acc"][-1] if cp_history["train_def_acc"] else 0.0
        logger.info("Card play complete. Declarer acc=%.3f, Defense acc=%.3f",
                     final_decl, final_def)

    # =====================================================================
    # Part 2: Trick Estimator Training
    # =====================================================================

    if not args.skip_trick_estimator:
        logger.info("=" * 60)
        logger.info("  Trick Estimator Training")
        logger.info("=" * 60)

        dds_fn = None
        if args.use_dds:
            try:
                from bridgezero.engine.dds_wrapper import solve_deal
                dds_fn = solve_deal
                logger.info("Using DDS for trick estimator labels")
            except RuntimeError:
                logger.warning("DDS unavailable, falling back to heuristic labels")

        if args.trick_data_path and Path(args.trick_data_path).exists():
            logger.info("Loading trick estimator data from %s", args.trick_data_path)
            te_samples = load_samples(Path(args.trick_data_path))
        else:
            logger.info("Generating %d trick estimator deals...", args.num_trick_deals)
            te_samples = generator.generate_trick_estimator_samples(
                args.num_trick_deals,
                dds_solve_fn=dds_fn,
            )
            logger.info("Generated %d trick estimator samples", len(te_samples))

            if args.save_data:
                save_dir = Path(args.save_data)
                save_samples(te_samples, save_dir / "trick_estimator_samples.pt")

        te_train, te_val = create_trick_estimator_dataloaders(
            te_samples,
            batch_size=min(batch_size * 2, 4096),
            val_fraction=0.1,
            num_workers=num_workers,
            seed=args.seed,
        )
        logger.info("Trick est DataLoaders: train=%d, val=%d batches",
                     len(te_train), len(te_val))

        trick_est = TrickEstimator()
        te_params = sum(p.numel() for p in trick_est.parameters())
        logger.info("Trick estimator: %d params (%.2f M)", te_params, te_params / 1e6)

        te_trainer = TrickEstimatorTrainer(
            model=trick_est,
            config=TrickEstimatorTrainerConfig(
                lr=lr,
                epochs=trick_epochs,
                use_bf16=use_bf16,
                checkpoint_dir=str(Path(args.checkpoint_dir) / "trick_estimator"),
                log_wandb=args.wandb,
                wandb_run_name=f"trick_est_{profile}",
            ),
        )

        te_history = te_trainer.train(te_train, te_val)

        final_mae = te_history["train_mae_tricks"][-1] if te_history["train_mae_tricks"] else 0.0
        logger.info("Trick estimator complete. Final MAE=%.3f tricks", final_mae)

    logger.info("All card play training complete.")


if __name__ == "__main__":
    main()
