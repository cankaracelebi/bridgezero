#!/usr/bin/env python3
"""Entry point for bidding supervised pre-training.

Usage:
    python scripts/train_bidding.py
    python scripts/train_bidding.py --hardware a4000_xeon --epochs 40 --batch-size 1024
    python scripts/train_bidding.py --num-deals 50000 --wandb

Generates synthetic training data from random deals + RuleAgent, then
trains the bidding network with concept probes.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bridgezero.engine.state import BIDDING_OBS_DIM
from bridgezero.engine.types import NUM_CALLS
from bridgezero.training.data_loader import (
    NUM_CONCEPTS,
    SyntheticBiddingGenerator,
    create_bidding_dataloaders,
    save_samples,
    load_samples,
)
from bridgezero.training.supervised import BiddingTrainer, BiddingTrainerConfig
from bridgezero.utils.hardware import detect_hardware

logger = logging.getLogger("bridgezero.train_bidding")


# ---------------------------------------------------------------------------
# Minimal bidding network (MLP baseline for Phase 1 supervised pre-training)
# The full Transformer network lives in bridgezero/bidding/network.py (TBD).
# This MLP is sufficient for supervised bootstrapping.
# ---------------------------------------------------------------------------

class BiddingMLP(nn.Module):
    """MLP bidding network with policy, value, and hidden outputs.

    Architecture:
        Linear(obs_dim -> hidden) -> ReLU -> LayerNorm
        -> [Linear(hidden -> hidden) -> ReLU -> LayerNorm] x (num_layers - 1)
        -> Policy head:  Linear(hidden -> NUM_CALLS)
        -> Value head:   Linear(hidden -> 1)
        -> Hidden output for probe attachment
    """

    def __init__(
        self,
        obs_dim: int = BIDDING_OBS_DIM,
        hidden_dim: int = 512,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim

        layers: list[nn.Module] = []
        layers.append(nn.Linear(obs_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.LayerNorm(hidden_dim))

        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))

        self.trunk = nn.Sequential(*layers)

        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, NUM_CALLS),
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),  # value in [-1, 1] for normalized scores
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=2**0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small init for output heads
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-2].weight, gain=0.01)
        nn.init.zeros_(self.value_head[-2].bias)

    def forward(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.trunk(obs)

        logits = self.policy_head(h)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)

        value = self.value_head(h)

        return {
            "logits": logits,
            "policy": F.softmax(logits, dim=-1),
            "value": value,
            "hidden": h,
        }


class ConceptProbes(nn.Module):
    """Simple linear probes for concept supervision.

    Takes hidden activations from the bidding network trunk and
    predicts NUM_CONCEPTS concept labels.
    """

    def __init__(self, hidden_dim: int = 512, num_concepts: int = NUM_CONCEPTS) -> None:
        super().__init__()
        self.probe = nn.Linear(hidden_dim, num_concepts)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.probe(hidden)


# ---------------------------------------------------------------------------
# Config loading from hardware YAML
# ---------------------------------------------------------------------------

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
        # Fallback: use omegaconf
        try:
            from omegaconf import OmegaConf
            cfg = OmegaConf.load(config_path)
            return OmegaConf.to_container(cfg, resolve=True)
        except ImportError:
            logger.warning("Neither pyyaml nor omegaconf available, using defaults")
            return {}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="BridgeZero bidding supervised pre-training")
    parser.add_argument("--hardware", type=str, default="auto",
                        help="Hardware profile name (e.g., a4000_xeon, a100x2_epyc, auto)")
    parser.add_argument("--num-deals", type=int, default=10000,
                        help="Number of synthetic deals to generate for training")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of training epochs (overrides config)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size (overrides config)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (overrides config)")
    parser.add_argument("--hidden-dim", type=int, default=512,
                        help="Hidden dimension for bidding MLP")
    parser.add_argument("--num-layers", type=int, default=4,
                        help="Number of MLP layers")
    parser.add_argument("--wandb", action="store_true",
                        help="Enable Weights & Biases logging")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Path to pre-generated training data (skip generation)")
    parser.add_argument("--save-data", type=str, default=None,
                        help="Path to save generated training data")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/bidding",
                        help="Directory for saving checkpoints")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="DataLoader workers (overrides config)")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Detect hardware
    hw_info = detect_hardware()
    logger.info(
        "Hardware: GPU=%s (%.1f GB) x%d, CPU=%s (%d cores)",
        hw_info.gpu_name, hw_info.gpu_vram_gb, hw_info.gpu_count,
        hw_info.cpu_name, hw_info.cpu_cores,
    )

    # Load hardware config
    profile = args.hardware
    if profile == "auto":
        profile = hw_info.recommended_profile
    hw_config = load_hardware_config(profile)
    phase1_cfg = hw_config.get("phase1_supervised", {}).get("bidding", {})
    logger.info("Using hardware profile: %s", profile)

    # Resolve hyperparameters (CLI > YAML > defaults)
    batch_size = args.batch_size or phase1_cfg.get("batch_size", 1024)
    epochs = args.epochs or phase1_cfg.get("epochs", 40)
    lr = args.lr or phase1_cfg.get("learning_rate", 3e-4)
    num_workers = args.num_workers or phase1_cfg.get("num_workers", 4)
    use_bf16 = hw_config.get("precision", "bf16") == "bf16"

    logger.info(
        "Config: batch_size=%d, epochs=%d, lr=%.1e, workers=%d, bf16=%s",
        batch_size, epochs, lr, num_workers, use_bf16,
    )

    # Set seed
    torch.manual_seed(args.seed)

    # --- Data ---
    if args.data_path and Path(args.data_path).exists():
        logger.info("Loading pre-generated data from %s", args.data_path)
        samples = load_samples(Path(args.data_path))
    else:
        logger.info("Generating %d synthetic deals with RuleAgent...", args.num_deals)
        generator = SyntheticBiddingGenerator(seed=args.seed)
        samples = generator.generate_bidding_samples(args.num_deals)
        logger.info("Generated %d bidding samples", len(samples))

        if args.save_data:
            save_samples(samples, Path(args.save_data))

    train_loader, val_loader = create_bidding_dataloaders(
        samples,
        batch_size=batch_size,
        val_fraction=0.1,
        num_workers=num_workers,
        seed=args.seed,
    )
    logger.info(
        "DataLoaders: train=%d batches, val=%d batches",
        len(train_loader), len(val_loader),
    )

    # --- Model ---
    model = BiddingMLP(
        obs_dim=BIDDING_OBS_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )
    probes = ConceptProbes(hidden_dim=args.hidden_dim)

    num_params = sum(p.numel() for p in model.parameters())
    num_probe_params = sum(p.numel() for p in probes.parameters())
    logger.info(
        "Model: %d params (%.2f M), Probes: %d params",
        num_params, num_params / 1e6, num_probe_params,
    )

    # --- Training ---
    trainer_config = BiddingTrainerConfig(
        lr=lr,
        epochs=epochs,
        use_bf16=use_bf16,
        checkpoint_dir=args.checkpoint_dir,
        log_wandb=args.wandb,
        wandb_run_name=f"bidding_supervised_{profile}",
        probe_lr=phase1_cfg.get("probe_lr", 1e-3),
    )

    trainer = BiddingTrainer(model=model, probes=probes, config=trainer_config)
    history = trainer.train(train_loader, val_loader)

    # --- Summary ---
    final_train_acc = history["train_policy_acc"][-1] if history["train_policy_acc"] else 0.0
    final_val_acc = history["val_policy_acc"][-1] if history["val_policy_acc"] else 0.0
    logger.info(
        "Training complete. Final train_acc=%.3f, val_acc=%.3f",
        final_train_acc, final_val_acc,
    )


if __name__ == "__main__":
    main()
