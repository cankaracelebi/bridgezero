"""Training stability: gradient monitoring, checkpoint rollback, EMA."""

from __future__ import annotations

import copy
import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class StabilityConfig:
    # Gradient spike detection
    grad_norm_window: int = 50          # rolling window for running average
    grad_spike_multiplier: float = 10.0 # spike = norm > multiplier * running_avg

    # Learning rate response to spikes
    lr_halve_duration: int = 50         # steps to keep halved LR

    # Checkpoint rollback
    performance_drop_threshold: float = 1.0  # IMP drop that triggers rollback

    # Exponential Moving Average
    ema_decay: float = 0.999


# ---------------------------------------------------------------------------
# Stability Monitor
# ---------------------------------------------------------------------------

class StabilityMonitor:
    """Monitors training health and takes corrective action.

    Three mechanisms:

    1. **Gradient norm tracking** -- keeps a rolling average and detects
       spikes (norm > ``spike_multiplier`` * running average).  On a
       spike the caller should halve the learning rate for
       ``lr_halve_duration`` steps.

    2. **Performance rollback** -- if the current evaluation IMP score
       drops more than ``performance_drop_threshold`` below the
       historical best, recommend rolling back to the best checkpoint.

    3. **Exponential Moving Average (EMA)** of policy weights for
       stable evaluation.

    Usage::

        monitor = StabilityMonitor()

        # After each PPO update
        spike = monitor.check_gradients(model)
        if spike:
            ppo.set_learning_rate(ppo.cfg.learning_rate / 2)

        # After evaluation
        rollback = monitor.check_performance(current_imp, best_imp)

        # Every step
        monitor.update_ema(model)
    """

    def __init__(self, config: StabilityConfig | None = None) -> None:
        self.cfg = config or StabilityConfig()

        # Gradient tracking
        self._grad_norms: deque[float] = deque(maxlen=self.cfg.grad_norm_window)
        self._spike_count: int = 0
        self._steps_since_spike: int = 0
        self._lr_halved: bool = False

        # Performance tracking
        self._best_imp: float = float("-inf")
        self._best_checkpoint_path: Path | None = None

        # EMA state
        self._ema_state: dict[str, torch.Tensor] | None = None

    # -----------------------------------------------------------------
    # Gradient monitoring
    # -----------------------------------------------------------------

    def record_grad_norm(self, grad_norm: float) -> None:
        """Record a gradient norm observation (called even when not checking)."""
        self._grad_norms.append(grad_norm)

    def check_gradients(self, model: nn.Module) -> bool:
        """Compute gradient norm for ``model`` and check for spikes.

        Call this *after* ``loss.backward()`` but *before*
        ``optimizer.step()`` (the gradients must still be attached).

        Returns:
            ``True`` if a gradient spike was detected.
        """
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        self._grad_norms.append(total_norm)

        if len(self._grad_norms) < 5:
            # Not enough history yet
            return False

        running_avg = sum(self._grad_norms) / len(self._grad_norms)
        is_spike = total_norm > self.cfg.grad_spike_multiplier * max(running_avg, 1e-7)

        if is_spike:
            self._spike_count += 1
            self._steps_since_spike = 0
            self._lr_halved = True
            logger.warning(
                "Gradient spike detected: norm=%.4f, running_avg=%.4f  (spike #%d)",
                total_norm, running_avg, self._spike_count,
            )
        else:
            self._steps_since_spike += 1
            if self._lr_halved and self._steps_since_spike >= self.cfg.lr_halve_duration:
                self._lr_halved = False
                logger.info("LR recovery: %d steps since last spike", self._steps_since_spike)

        return is_spike

    @property
    def should_halve_lr(self) -> bool:
        """Whether the learning rate should currently be halved."""
        return self._lr_halved

    @property
    def spike_count(self) -> int:
        return self._spike_count

    # -----------------------------------------------------------------
    # Performance rollback
    # -----------------------------------------------------------------

    def check_performance(
        self,
        current_imp: float,
        best_imp: float | None = None,
    ) -> bool:
        """Check whether performance has degraded enough to warrant rollback.

        Args:
            current_imp: Current evaluation IMP score.
            best_imp: Override for historical best.  If ``None`` the
                internally tracked value is used.

        Returns:
            ``True`` if rollback is recommended.
        """
        ref = best_imp if best_imp is not None else self._best_imp

        if current_imp > self._best_imp:
            self._best_imp = current_imp

        drop = ref - current_imp
        should_rollback = drop > self.cfg.performance_drop_threshold

        if should_rollback:
            logger.warning(
                "Performance drop: current=%.3f, best=%.3f, drop=%.3f -- recommending rollback",
                current_imp, ref, drop,
            )
        return should_rollback

    def set_best_checkpoint(self, path: str | Path, imp: float) -> None:
        self._best_checkpoint_path = Path(path)
        self._best_imp = imp

    @property
    def best_checkpoint_path(self) -> Path | None:
        return self._best_checkpoint_path

    # -----------------------------------------------------------------
    # Rollback helper
    # -----------------------------------------------------------------

    def rollback(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        map_location: str | torch.device = "cpu",
    ) -> bool:
        """Restore model (and optionally optimizer) from the best checkpoint.

        Returns ``True`` if rollback succeeded, ``False`` if no
        checkpoint was stored.
        """
        if self._best_checkpoint_path is None or not self._best_checkpoint_path.exists():
            logger.error("No valid best checkpoint to rollback to")
            return False

        state = torch.load(self._best_checkpoint_path, map_location=map_location, weights_only=False)

        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
            if optimizer is not None and "optimizer_state_dict" in state:
                optimizer.load_state_dict(state["optimizer_state_dict"])
        else:
            model.load_state_dict(state)

        logger.info("Rolled back to checkpoint: %s", self._best_checkpoint_path)
        return True

    # -----------------------------------------------------------------
    # Exponential Moving Average
    # -----------------------------------------------------------------

    def update_ema(self, model: nn.Module) -> None:
        """Update the EMA shadow weights from the current model.

        The EMA tracks a slow-moving average of model parameters:
            ema_param = decay * ema_param + (1 - decay) * param
        """
        decay = self.cfg.ema_decay

        if self._ema_state is None:
            # Initialise EMA as a deep copy of the model parameters
            self._ema_state = {
                name: param.data.clone()
                for name, param in model.named_parameters()
            }
            return

        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self._ema_state:
                    self._ema_state[name].mul_(decay).add_(param.data, alpha=1.0 - decay)

    def get_ema_state_dict(self) -> dict[str, torch.Tensor]:
        """Return the EMA shadow weights as a state dict.

        Raises ``RuntimeError`` if ``update_ema`` has never been called.
        """
        if self._ema_state is None:
            raise RuntimeError("EMA has not been initialised -- call update_ema at least once")
        return dict(self._ema_state)

    def apply_ema(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Swap model weights with EMA weights.

        Returns the *original* state dict so the caller can restore it
        after evaluation::

            original = monitor.apply_ema(model)
            evaluate(model)
            model.load_state_dict(original)
        """
        original = {name: param.data.clone() for name, param in model.named_parameters()}
        ema = self.get_ema_state_dict()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in ema:
                    param.data.copy_(ema[name])
        return original

    # -----------------------------------------------------------------
    # Summary / logging
    # -----------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a dict of monitor statistics suitable for logging."""
        grad_avg = (
            sum(self._grad_norms) / len(self._grad_norms)
            if self._grad_norms else 0.0
        )
        return {
            "grad_norm_avg": grad_avg,
            "grad_spike_count": self._spike_count,
            "lr_halved": self._lr_halved,
            "best_imp": self._best_imp,
            "ema_initialised": self._ema_state is not None,
        }
