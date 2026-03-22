"""Supervised pre-training loops for bidding and card play.

BiddingTrainer  -- trains bidding network + probes on expert data.
CardPlayTrainer -- trains declarer and defense networks on expert play.
TrickEstimatorTrainer -- trains trick estimator on DDS results.

All trainers support BF16 mixed precision via torch.amp and optional
Weights & Biases logging.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from bridgezero.engine.types import NUM_CALLS
from bridgezero.training.data_loader import NUM_CONCEPTS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_device() -> torch.device:
    """Return best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _accuracy(logits: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """Compute top-1 accuracy, optionally masked."""
    if mask is not None:
        logits = logits.masked_fill(~mask, -1e9)
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


# ---------------------------------------------------------------------------
# Bidding Trainer
# ---------------------------------------------------------------------------

@dataclass
class BiddingTrainerConfig:
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 40
    warmup_steps: int = 1000
    policy_weight: float = 1.0
    value_weight: float = 0.5
    probe_weight: float = 0.3
    probe_lr: float = 1e-3
    use_bf16: bool = True
    checkpoint_dir: str = "checkpoints/bidding"
    checkpoint_every: int = 5
    log_wandb: bool = False
    wandb_project: str = "bridgezero"
    wandb_run_name: Optional[str] = None


class BiddingTrainer:
    """Train bidding network + concept probes on expert data.

    Losses:
    - Policy loss: CrossEntropy on bid prediction (masked to legal bids)
    - Value loss: MSE on DDS-normalized score
    - Probe loss: CrossEntropy per concept (separate optimizer, on h.detach())

    Parameters
    ----------
    model : nn.Module
        Bidding network with forward(obs) -> {logits, value, hidden}.
        The model's forward must return a dict with at least 'logits' and
        'value' keys, and optionally 'hidden' for probe attachment.
    probes : nn.Module or None
        Probe module with forward(hidden) -> [num_concepts] logits.
        If None, no probe loss is computed.
    config : BiddingTrainerConfig
        Training hyperparameters.
    """

    def __init__(
        self,
        model: nn.Module,
        probes: Optional[nn.Module] = None,
        config: Optional[BiddingTrainerConfig] = None,
    ) -> None:
        self.config = config or BiddingTrainerConfig()
        self.device = _get_device()

        self.model = model.to(self.device)
        self.probes = probes.to(self.device) if probes is not None else None

        # Main optimizer (model only, not probes)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        # Probe optimizer (separate, as specified in TRAINING.md)
        self.probe_optimizer: Optional[AdamW] = None
        if self.probes is not None:
            self.probe_optimizer = AdamW(
                self.probes.parameters(),
                lr=self.config.probe_lr,
                weight_decay=0.0,
            )

        # Mixed precision
        self.use_amp = self.config.use_bf16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # W&B
        self._wandb_run = None
        if self.config.log_wandb:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name or "bidding_supervised",
                    config=vars(self.config),
                )
            except ImportError:
                logger.warning("wandb not available, skipping logging")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> dict[str, list[float]]:
        """Run the full supervised training loop.

        Returns
        -------
        Dictionary of metric name -> list of per-epoch values.
        """
        scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.epochs * len(train_loader),
            eta_min=self.config.lr * 0.01,
        )

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_policy_acc": [],
            "val_loss": [],
            "val_policy_acc": [],
        }

        global_step = 0

        for epoch in range(1, self.config.epochs + 1):
            # --- Training ---
            self.model.train()
            if self.probes is not None:
                self.probes.train()

            epoch_loss = 0.0
            epoch_policy_acc = 0.0
            epoch_samples = 0
            t0 = time.time()

            for batch in train_loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                bs = batch["obs"].size(0)

                amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
                    out = self.model(batch["obs"], legal_mask=batch["legal_mask"])
                    logits = out["logits"]
                    value = out["value"]

                    # Policy loss
                    policy_loss = F.cross_entropy(logits, batch["target_bid"])

                    # Value loss
                    value_target = batch["value_target"].unsqueeze(-1)
                    value_loss = F.mse_loss(value, value_target)

                    # Total loss for model
                    loss = (
                        self.config.policy_weight * policy_loss
                        + self.config.value_weight * value_loss
                    )

                # Model backward
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                scheduler.step()

                # Probe training (separate optimizer, detached hidden)
                if self.probes is not None and self.probe_optimizer is not None:
                    with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
                        hidden = out.get("hidden")
                        if hidden is not None:
                            hidden_det = hidden.detach()
                            probe_out = self.probes(hidden_det)
                            probe_loss = self._compute_probe_loss(
                                probe_out, batch["concept_labels"]
                            )
                        else:
                            probe_loss = torch.tensor(0.0, device=self.device)

                    self.probe_optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(probe_loss).backward()
                    self.scaler.step(self.probe_optimizer)
                    self.scaler.update()

                # Metrics
                acc = _accuracy(logits, batch["target_bid"], batch["legal_mask"])
                epoch_loss += loss.item() * bs
                epoch_policy_acc += acc * bs
                epoch_samples += bs
                global_step += 1

                if self._wandb_run is not None:
                    log_dict = {
                        "train/step_loss": loss.item(),
                        "train/policy_loss": policy_loss.item(),
                        "train/value_loss": value_loss.item(),
                        "train/policy_acc": acc,
                        "train/lr": scheduler.get_last_lr()[0],
                        "global_step": global_step,
                    }
                    if self.probes is not None and hidden is not None:
                        log_dict["train/probe_loss"] = probe_loss.item()
                    self._wandb_run.log(log_dict)

            epoch_loss /= max(epoch_samples, 1)
            epoch_policy_acc /= max(epoch_samples, 1)
            history["train_loss"].append(epoch_loss)
            history["train_policy_acc"].append(epoch_policy_acc)

            elapsed = time.time() - t0

            # --- Validation ---
            val_loss, val_acc = 0.0, 0.0
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader)
            history["val_loss"].append(val_loss)
            history["val_policy_acc"].append(val_acc)

            logger.info(
                "Epoch %d/%d  train_loss=%.4f  train_acc=%.3f  "
                "val_loss=%.4f  val_acc=%.3f  time=%.1fs",
                epoch, self.config.epochs,
                epoch_loss, epoch_policy_acc,
                val_loss, val_acc, elapsed,
            )

            if self._wandb_run is not None:
                self._wandb_run.log({
                    "epoch": epoch,
                    "epoch/train_loss": epoch_loss,
                    "epoch/train_acc": epoch_policy_acc,
                    "epoch/val_loss": val_loss,
                    "epoch/val_acc": val_acc,
                })

            # Checkpoint
            if epoch % self.config.checkpoint_every == 0:
                self._save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", epoch)

        # Save final checkpoint
        self._save_checkpoint(ckpt_dir / "final.pt", self.config.epochs)

        if self._wandb_run is not None:
            self._wandb_run.finish()

        return history

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> tuple[float, float]:
        """Run validation and return (loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_samples = 0

        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        for batch in val_loader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            bs = batch["obs"].size(0)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
                out = self.model(batch["obs"], legal_mask=batch["legal_mask"])
                logits = out["logits"]
                value = out["value"]

                policy_loss = F.cross_entropy(logits, batch["target_bid"])
                value_target = batch["value_target"].unsqueeze(-1)
                value_loss = F.mse_loss(value, value_target)
                loss = (
                    self.config.policy_weight * policy_loss
                    + self.config.value_weight * value_loss
                )

            acc = _accuracy(logits, batch["target_bid"], batch["legal_mask"])
            total_loss += loss.item() * bs
            total_acc += acc * bs
            total_samples += bs

        return (
            total_loss / max(total_samples, 1),
            total_acc / max(total_samples, 1),
        )

    def _compute_probe_loss(
        self,
        probe_output: torch.Tensor,
        concept_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute probe supervision loss.

        For binary/categorical concepts, use BCE.
        For continuous concepts, use MSE.
        We treat all concepts with BCE for simplicity (labels are 0/1 or continuous in [0,1]).
        """
        return F.binary_cross_entropy_with_logits(probe_output, concept_labels)

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.probes is not None:
            state["probes_state_dict"] = self.probes.state_dict()
        if self.probe_optimizer is not None:
            state["probe_optimizer_state_dict"] = self.probe_optimizer.state_dict()
        torch.save(state, path)
        logger.info("Saved checkpoint: %s", path)


# ---------------------------------------------------------------------------
# Card Play Trainer
# ---------------------------------------------------------------------------

@dataclass
class CardPlayTrainerConfig:
    lr: float = 1e-3
    weight_decay: float = 0.01
    epochs: int = 20
    policy_weight: float = 1.0
    value_weight: float = 0.5
    use_bf16: bool = True
    checkpoint_dir: str = "checkpoints/cardplay"
    checkpoint_every: int = 5
    log_wandb: bool = False
    wandb_project: str = "bridgezero"
    wandb_run_name: Optional[str] = None


class CardPlayTrainer:
    """Train declarer and defense networks on expert play data.

    Loss per network:
    - Policy: CrossEntropy(card_logits[legal_mask], expert_card)
    - Value: MSE(value, tricks_target)

    The trainer automatically routes samples to the correct network based
    on the ``is_declarer`` flag.

    Parameters
    ----------
    declarer_net : nn.Module
        Declarer network with forward(obs, legal_mask) -> {logits, value}.
    defense_net : nn.Module
        Defense network with same interface.
    config : CardPlayTrainerConfig
    """

    def __init__(
        self,
        declarer_net: nn.Module,
        defense_net: nn.Module,
        config: Optional[CardPlayTrainerConfig] = None,
    ) -> None:
        self.config = config or CardPlayTrainerConfig()
        self.device = _get_device()

        self.declarer_net = declarer_net.to(self.device)
        self.defense_net = defense_net.to(self.device)

        self.decl_optimizer = AdamW(
            self.declarer_net.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.def_optimizer = AdamW(
            self.defense_net.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        self.use_amp = self.config.use_bf16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self._wandb_run = None
        if self.config.log_wandb:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name or "cardplay_supervised",
                    config=vars(self.config),
                )
            except ImportError:
                logger.warning("wandb not available, skipping logging")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> dict[str, list[float]]:
        """Run the full card play training loop."""
        decl_scheduler = CosineAnnealingLR(
            self.decl_optimizer,
            T_max=self.config.epochs * len(train_loader),
            eta_min=self.config.lr * 0.01,
        )
        def_scheduler = CosineAnnealingLR(
            self.def_optimizer,
            T_max=self.config.epochs * len(train_loader),
            eta_min=self.config.lr * 0.01,
        )

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        history: dict[str, list[float]] = {
            "train_decl_loss": [],
            "train_def_loss": [],
            "train_decl_acc": [],
            "train_def_acc": [],
            "val_decl_acc": [],
            "val_def_acc": [],
        }

        global_step = 0

        for epoch in range(1, self.config.epochs + 1):
            self.declarer_net.train()
            self.defense_net.train()

            ep_decl_loss, ep_def_loss = 0.0, 0.0
            ep_decl_acc, ep_def_acc = 0.0, 0.0
            ep_decl_n, ep_def_n = 0, 0
            t0 = time.time()

            for batch in train_loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                is_decl = batch["is_declarer"]

                # Split batch into declarer and defender samples
                decl_mask = is_decl
                def_mask = ~is_decl

                # Train declarer net
                if decl_mask.any():
                    d_loss, d_acc, d_n = self._train_step(
                        self.declarer_net, self.decl_optimizer, self.scaler,
                        batch, decl_mask,
                    )
                    ep_decl_loss += d_loss * d_n
                    ep_decl_acc += d_acc * d_n
                    ep_decl_n += d_n

                # Train defense net
                if def_mask.any():
                    d_loss, d_acc, d_n = self._train_step(
                        self.defense_net, self.def_optimizer, self.scaler,
                        batch, def_mask,
                    )
                    ep_def_loss += d_loss * d_n
                    ep_def_acc += d_acc * d_n
                    ep_def_n += d_n

                decl_scheduler.step()
                def_scheduler.step()
                global_step += 1

            ep_decl_loss /= max(ep_decl_n, 1)
            ep_def_loss /= max(ep_def_n, 1)
            ep_decl_acc /= max(ep_decl_n, 1)
            ep_def_acc /= max(ep_def_n, 1)

            history["train_decl_loss"].append(ep_decl_loss)
            history["train_def_loss"].append(ep_def_loss)
            history["train_decl_acc"].append(ep_decl_acc)
            history["train_def_acc"].append(ep_def_acc)

            elapsed = time.time() - t0

            # Validation
            val_decl_acc, val_def_acc = 0.0, 0.0
            if val_loader is not None:
                val_decl_acc, val_def_acc = self._validate(val_loader)
            history["val_decl_acc"].append(val_decl_acc)
            history["val_def_acc"].append(val_def_acc)

            logger.info(
                "Epoch %d/%d  decl_loss=%.4f  decl_acc=%.3f  "
                "def_loss=%.4f  def_acc=%.3f  "
                "val_decl_acc=%.3f  val_def_acc=%.3f  time=%.1fs",
                epoch, self.config.epochs,
                ep_decl_loss, ep_decl_acc,
                ep_def_loss, ep_def_acc,
                val_decl_acc, val_def_acc, elapsed,
            )

            if self._wandb_run is not None:
                self._wandb_run.log({
                    "epoch": epoch,
                    "epoch/decl_loss": ep_decl_loss,
                    "epoch/def_loss": ep_def_loss,
                    "epoch/decl_acc": ep_decl_acc,
                    "epoch/def_acc": ep_def_acc,
                    "epoch/val_decl_acc": val_decl_acc,
                    "epoch/val_def_acc": val_def_acc,
                })

            if epoch % self.config.checkpoint_every == 0:
                self._save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", epoch)

        self._save_checkpoint(ckpt_dir / "final.pt", self.config.epochs)

        if self._wandb_run is not None:
            self._wandb_run.finish()

        return history

    def _train_step(
        self,
        net: nn.Module,
        optimizer: AdamW,
        scaler: torch.amp.GradScaler,
        batch: dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> tuple[float, float, int]:
        """Single training step for one network on masked subset of batch."""
        obs = batch["obs"][mask]
        legal_mask = batch["legal_mask"][mask]
        target_card = batch["target_card"][mask]
        tricks_target = batch["tricks_target"][mask]
        n = obs.size(0)

        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
            out = net(obs, legal_mask)
            logits = out["logits"]
            value = out["value"]

            policy_loss = F.cross_entropy(logits, target_card)
            value_loss = F.mse_loss(value.squeeze(-1), tricks_target)
            loss = self.config.policy_weight * policy_loss + self.config.value_weight * value_loss

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        acc = _accuracy(logits, target_card, legal_mask)
        return loss.item(), acc, n

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> tuple[float, float]:
        """Return (declarer_acc, defense_acc) on validation set."""
        self.declarer_net.eval()
        self.defense_net.eval()

        decl_acc, def_acc = 0.0, 0.0
        decl_n, def_n = 0, 0

        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        for batch in val_loader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            is_decl = batch["is_declarer"]

            for is_declarer_side, net in [(True, self.declarer_net), (False, self.defense_net)]:
                sel = is_decl if is_declarer_side else ~is_decl
                if not sel.any():
                    continue
                obs = batch["obs"][sel]
                legal = batch["legal_mask"][sel]
                target = batch["target_card"][sel]
                n = obs.size(0)

                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
                    out = net(obs, legal)
                    acc = _accuracy(out["logits"], target, legal)

                if is_declarer_side:
                    decl_acc += acc * n
                    decl_n += n
                else:
                    def_acc += acc * n
                    def_n += n

        return (
            decl_acc / max(decl_n, 1),
            def_acc / max(def_n, 1),
        )

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "declarer_state_dict": self.declarer_net.state_dict(),
            "defense_state_dict": self.defense_net.state_dict(),
            "decl_optimizer": self.decl_optimizer.state_dict(),
            "def_optimizer": self.def_optimizer.state_dict(),
        }
        torch.save(state, path)
        logger.info("Saved card play checkpoint: %s", path)


# ---------------------------------------------------------------------------
# Trick Estimator Trainer
# ---------------------------------------------------------------------------

@dataclass
class TrickEstimatorTrainerConfig:
    lr: float = 1e-3
    weight_decay: float = 0.01
    epochs: int = 20
    use_bf16: bool = True
    checkpoint_dir: str = "checkpoints/trick_estimator"
    checkpoint_every: int = 5
    log_wandb: bool = False
    wandb_project: str = "bridgezero"
    wandb_run_name: Optional[str] = None


class TrickEstimatorTrainer:
    """Train trick estimator on DDS results.

    Loss: MSE between predicted and actual tricks (both normalized by /13).

    Parameters
    ----------
    model : nn.Module
        TrickEstimator network with forward(x) -> Tensor [batch, 1].
    config : TrickEstimatorTrainerConfig
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrickEstimatorTrainerConfig] = None,
    ) -> None:
        self.config = config or TrickEstimatorTrainerConfig()
        self.device = _get_device()
        self.model = model.to(self.device)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        self.use_amp = self.config.use_bf16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self._wandb_run = None
        if self.config.log_wandb:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name or "trick_estimator",
                    config=vars(self.config),
                )
            except ImportError:
                logger.warning("wandb not available, skipping logging")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> dict[str, list[float]]:
        """Run the full trick estimator training loop."""
        scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.epochs * len(train_loader),
            eta_min=self.config.lr * 0.01,
        )

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        history: dict[str, list[float]] = {
            "train_mse": [],
            "train_mae_tricks": [],
            "val_mse": [],
            "val_mae_tricks": [],
        }

        global_step = 0

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            ep_mse, ep_mae, ep_n = 0.0, 0.0, 0
            t0 = time.time()

            for batch in train_loader:
                deal_tensor = batch["deal_tensor"].to(self.device, non_blocking=True)
                dds_tricks = batch["dds_tricks"].to(self.device, non_blocking=True)
                bs = deal_tensor.size(0)

                amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
                    pred = self.model(deal_tensor).squeeze(-1)  # [batch]
                    # pred is in [0, 13], target is in [0, 1] (normalized)
                    pred_norm = pred / 13.0
                    loss = F.mse_loss(pred_norm, dds_tricks)

                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                scheduler.step()

                # MAE in actual tricks (un-normalized)
                with torch.no_grad():
                    mae = (pred - dds_tricks * 13.0).abs().mean().item()

                ep_mse += loss.item() * bs
                ep_mae += mae * bs
                ep_n += bs
                global_step += 1

                if self._wandb_run is not None:
                    self._wandb_run.log({
                        "train/step_mse": loss.item(),
                        "train/step_mae_tricks": mae,
                        "train/lr": scheduler.get_last_lr()[0],
                        "global_step": global_step,
                    })

            ep_mse /= max(ep_n, 1)
            ep_mae /= max(ep_n, 1)
            history["train_mse"].append(ep_mse)
            history["train_mae_tricks"].append(ep_mae)

            elapsed = time.time() - t0

            val_mse, val_mae = 0.0, 0.0
            if val_loader is not None:
                val_mse, val_mae = self._validate(val_loader)
            history["val_mse"].append(val_mse)
            history["val_mae_tricks"].append(val_mae)

            logger.info(
                "Epoch %d/%d  train_mse=%.6f  train_mae=%.3f tricks  "
                "val_mse=%.6f  val_mae=%.3f tricks  time=%.1fs",
                epoch, self.config.epochs,
                ep_mse, ep_mae, val_mse, val_mae, elapsed,
            )

            if self._wandb_run is not None:
                self._wandb_run.log({
                    "epoch": epoch,
                    "epoch/train_mse": ep_mse,
                    "epoch/train_mae": ep_mae,
                    "epoch/val_mse": val_mse,
                    "epoch/val_mae": val_mae,
                })

            if epoch % self.config.checkpoint_every == 0:
                self._save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", epoch)

        self._save_checkpoint(ckpt_dir / "final.pt", self.config.epochs)

        if self._wandb_run is not None:
            self._wandb_run.finish()

        return history

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> tuple[float, float]:
        """Return (mse, mae_tricks) on validation set."""
        self.model.eval()
        total_mse, total_mae, total_n = 0.0, 0.0, 0

        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        for batch in val_loader:
            deal_tensor = batch["deal_tensor"].to(self.device, non_blocking=True)
            dds_tricks = batch["dds_tricks"].to(self.device, non_blocking=True)
            bs = deal_tensor.size(0)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=amp_dtype):
                pred = self.model(deal_tensor).squeeze(-1)
                pred_norm = pred / 13.0
                mse = F.mse_loss(pred_norm, dds_tricks).item()

            mae = (pred - dds_tricks * 13.0).abs().mean().item()
            total_mse += mse * bs
            total_mae += mae * bs
            total_n += bs

        return (
            total_mse / max(total_n, 1),
            total_mae / max(total_n, 1),
        )

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(state, path)
        logger.info("Saved trick estimator checkpoint: %s", path)
