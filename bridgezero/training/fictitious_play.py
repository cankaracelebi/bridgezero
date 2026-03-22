"""Fictitious Self-Play: sample opponents from historical checkpoints."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint metadata
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CheckpointMeta:
    """Metadata for a single stored checkpoint."""
    path: Path
    step: int
    elo: float = 0.0
    imp_vs_rule: float = 0.0  # average IMP vs rule-based baseline


# ---------------------------------------------------------------------------
# Checkpoint store
# ---------------------------------------------------------------------------

class CheckpointStore:
    """Manages historical checkpoints for Fictitious Self-Play (FSP).

    During self-play training the current policy plays against opponents
    sampled *uniformly at random* from a growing pool of past
    checkpoints.  This prevents the policy from over-fitting to its own
    most-recent self and encourages robust strategies.

    Usage::

        store = CheckpointStore(root_dir="checkpoints/fsp")
        store.add(path, step=500, elo=1200)

        opponent_path = store.sample()
        opponent = store.load_opponent(opponent_path, network_cls)
    """

    def __init__(
        self,
        root_dir: str | Path = "checkpoints/fsp",
        max_checkpoints: int = 200,
        rng_seed: int | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self._rng = random.Random(rng_seed)
        self._checkpoints: list[CheckpointMeta] = []

    # -----------------------------------------------------------------
    # Add / remove
    # -----------------------------------------------------------------

    def add(
        self,
        checkpoint_path: str | Path,
        step: int,
        elo: float = 0.0,
        imp_vs_rule: float = 0.0,
    ) -> None:
        """Register a checkpoint in the store.

        The file at ``checkpoint_path`` must already exist on disk (this
        method does not copy it).  If the store exceeds
        ``max_checkpoints``, the oldest (lowest-step) entry is evicted.
        """
        path = Path(checkpoint_path)
        meta = CheckpointMeta(
            path=path,
            step=step,
            elo=elo,
            imp_vs_rule=imp_vs_rule,
        )
        self._checkpoints.append(meta)

        # Evict oldest if over capacity (keep the very first -- the
        # supervised checkpoint -- because it provides strategic
        # diversity).
        if len(self._checkpoints) > self.max_checkpoints:
            # Remove second-oldest (index 1) to preserve the seed
            self._checkpoints.pop(1)

        logger.info(
            "FSP store: added step=%d elo=%.0f  (total %d)",
            step, elo, len(self._checkpoints),
        )

    # -----------------------------------------------------------------
    # Sampling
    # -----------------------------------------------------------------

    def sample(self) -> Path:
        """Sample a checkpoint path uniformly at random.

        Raises ``RuntimeError`` if the store is empty.
        """
        if not self._checkpoints:
            raise RuntimeError("CheckpointStore is empty -- add at least one checkpoint")
        meta = self._rng.choice(self._checkpoints)
        return meta.path

    def sample_weighted_recent(self, recency_weight: float = 0.7) -> Path:
        """Sample with higher probability for more recent checkpoints.

        ``recency_weight`` controls how much to favour recent entries:
        0.0 = uniform, 1.0 = heavily favour newest.
        """
        if not self._checkpoints:
            raise RuntimeError("CheckpointStore is empty")
        n = len(self._checkpoints)
        if n == 1:
            return self._checkpoints[0].path

        # Linear weights from (1 - rw) to 1.0
        weights = [
            (1.0 - recency_weight) + recency_weight * (i / (n - 1))
            for i in range(n)
        ]
        meta = self._rng.choices(self._checkpoints, weights=weights, k=1)[0]
        return meta.path

    # -----------------------------------------------------------------
    # Loading
    # -----------------------------------------------------------------

    def load_opponent(
        self,
        checkpoint_path: str | Path,
        network: nn.Module,
        map_location: str | torch.device = "cpu",
    ) -> nn.Module:
        """Load network weights from a checkpoint file.

        The checkpoint is expected to be a dict saved by
        ``torch.save`` containing at least a ``"model_state_dict"`` key.
        If the file is a raw state dict the method also handles that.

        Args:
            checkpoint_path: path to the ``.pt`` file.
            network: an *already-instantiated* module whose
                ``load_state_dict`` will be called.
            map_location: device to map tensors to.

        Returns:
            The same ``network`` with loaded weights (in eval mode).
        """
        path = Path(checkpoint_path)
        state = torch.load(path, map_location=map_location, weights_only=False)

        if isinstance(state, dict) and "model_state_dict" in state:
            network.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            network.load_state_dict(state["state_dict"])
        else:
            # Assume it is a raw state dict
            network.load_state_dict(state)

        network.eval()
        return network

    # -----------------------------------------------------------------
    # Saving helper
    # -----------------------------------------------------------------

    def save_checkpoint(
        self,
        network: nn.Module,
        step: int,
        elo: float = 0.0,
        imp_vs_rule: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Save network weights and register the checkpoint.

        Returns the path of the saved file.
        """
        filename = self.root_dir / f"checkpoint_step{step:06d}.pt"
        payload: dict[str, Any] = {
            "model_state_dict": network.state_dict(),
            "step": step,
            "elo": elo,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, filename)
        self.add(filename, step=step, elo=elo, imp_vs_rule=imp_vs_rule)
        return filename

    # -----------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self._checkpoints)

    def best_checkpoint(self) -> CheckpointMeta | None:
        """Return the checkpoint with the highest Elo."""
        if not self._checkpoints:
            return None
        return max(self._checkpoints, key=lambda m: m.elo)

    def all_checkpoints(self) -> list[CheckpointMeta]:
        return list(self._checkpoints)

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"CheckpointStore(n={self.size}, root={self.root_dir})"
