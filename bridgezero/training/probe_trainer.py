"""Continuous probe retraining to keep probes accurate as encoder evolves."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ProbeTrainerConfig:
    retrain_interval: int = 200       # retrain every N self-play steps
    retrain_epochs: int = 5           # SGD epochs per retrain
    retrain_batch_size: int = 256
    retrain_lr: float = 1e-3
    staleness_threshold: float = 0.05 # accuracy drop that triggers alert
    recent_buffer_size: int = 50_000  # max recent (h, label) pairs to keep
    supervised_mix_ratio: float = 0.5 # fraction of supervised data in retrain


# ---------------------------------------------------------------------------
# Lightweight concept probe
# ---------------------------------------------------------------------------

class ConceptProbe(nn.Module):
    """A single concept probe: linear or 1-hidden-layer MLP.

    The probe maps a frozen encoder hidden state to a concept prediction
    (binary or multi-class).
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        hidden_dim: int = 0,
        name: str = "",
    ) -> None:
        super().__init__()
        self.name = name
        self.num_classes = num_classes

        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.net = nn.Linear(input_dim, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Return logits (batch, num_classes)."""
        return self.net(h)


# ---------------------------------------------------------------------------
# Probe Trainer
# ---------------------------------------------------------------------------

class ProbeTrainer:
    """Retrains concept probes asynchronously as the encoder evolves.

    During self-play training the encoder's latent space drifts.  This
    module periodically retrains all concept probes on a mix of
    supervised data and recent self-play data (where the true hand is
    known) to keep them accurate.

    Usage::

        pt = ProbeTrainer(probes, encoder, config)

        # During self-play -- collect latent / label pairs
        pt.add_recent(h_batch, labels_dict)

        # Periodically
        if step % config.retrain_interval == 0:
            metrics = pt.retrain(supervised_data)
    """

    def __init__(
        self,
        probes: dict[str, ConceptProbe],
        encoder: nn.Module,
        config: ProbeTrainerConfig | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.probes = probes   # name -> ConceptProbe
        self.encoder = encoder
        self.cfg = config or ProbeTrainerConfig()
        self.device = torch.device(device)

        # Recent self-play data: deque of (h_tensor, {probe_name: label_tensor})
        self._recent_h: deque[torch.Tensor] = deque(maxlen=self.cfg.recent_buffer_size)
        self._recent_labels: dict[str, deque[torch.Tensor]] = {
            name: deque(maxlen=self.cfg.recent_buffer_size)
            for name in probes
        }

        # Per-probe accuracy history for staleness detection
        self._accuracy_history: dict[str, list[float]] = {name: [] for name in probes}

    # -----------------------------------------------------------------
    # Collecting recent data
    # -----------------------------------------------------------------

    def add_recent(
        self,
        h_batch: torch.Tensor,
        labels: dict[str, torch.Tensor],
    ) -> None:
        """Buffer a batch of (latent, concept_label) pairs from self-play.

        Args:
            h_batch: encoder outputs, shape (B, hidden_dim), *detached*.
            labels: mapping from probe name to label tensor of shape (B,).
        """
        h_batch = h_batch.detach().cpu()
        for i in range(h_batch.size(0)):
            self._recent_h.append(h_batch[i])
            for name in self.probes:
                if name in labels:
                    self._recent_labels[name].append(labels[name][i].detach().cpu())

    @property
    def recent_size(self) -> int:
        return len(self._recent_h)

    # -----------------------------------------------------------------
    # Encode supervised observations through the *current* encoder
    # -----------------------------------------------------------------

    @torch.no_grad()
    def _encode_supervised(
        self,
        obs_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Pass supervised observations through the frozen encoder."""
        self.encoder.eval()
        obs_batch = obs_batch.to(self.device)
        h = self.encoder(obs_batch)
        return h.cpu()

    # -----------------------------------------------------------------
    # Retrain all probes
    # -----------------------------------------------------------------

    def retrain(
        self,
        supervised_obs: torch.Tensor | None = None,
        supervised_labels: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Retrain every probe on a mix of supervised and recent data.

        Args:
            supervised_obs: observations from the supervised dataset
                (raw, not yet encoded), shape (N, obs_dim).
            supervised_labels: mapping from probe name to label tensor (N,).

        Returns:
            Dictionary of per-probe accuracy after retraining.
        """
        metrics: dict[str, float] = {}

        # Encode supervised observations through the current encoder
        sup_h: torch.Tensor | None = None
        if supervised_obs is not None:
            sup_h = self._encode_supervised(supervised_obs)

        # Build recent data tensors
        recent_h: torch.Tensor | None = None
        if self._recent_h:
            recent_h = torch.stack(list(self._recent_h))

        for name, probe in self.probes.items():
            acc = self._retrain_one_probe(
                probe,
                name,
                sup_h,
                supervised_labels.get(name) if supervised_labels else None,
                recent_h,
            )
            metrics[f"probe_acc/{name}"] = acc
            self._accuracy_history[name].append(acc)

        # Staleness detection
        stale = self._detect_staleness()
        for name in stale:
            metrics[f"probe_stale/{name}"] = 1.0
            logger.warning("Probe '%s' is stale (accuracy dropped >%.1f%%)", name, self.cfg.staleness_threshold * 100)

        metrics["probe_stale_count"] = float(len(stale))
        return metrics

    def _retrain_one_probe(
        self,
        probe: ConceptProbe,
        name: str,
        sup_h: torch.Tensor | None,
        sup_labels: torch.Tensor | None,
        recent_h: torch.Tensor | None,
    ) -> float:
        """Retrain a single probe and return its accuracy."""
        # Collect training data
        all_h_parts: list[torch.Tensor] = []
        all_label_parts: list[torch.Tensor] = []

        if sup_h is not None and sup_labels is not None:
            all_h_parts.append(sup_h)
            all_label_parts.append(sup_labels)

        if recent_h is not None and name in self._recent_labels and self._recent_labels[name]:
            rec_labels = torch.stack(list(self._recent_labels[name]))
            n = min(recent_h.size(0), rec_labels.size(0))
            all_h_parts.append(recent_h[:n])
            all_label_parts.append(rec_labels[:n])

        if not all_h_parts:
            return 0.0

        train_h = torch.cat(all_h_parts, dim=0)
        train_labels = torch.cat(all_label_parts, dim=0).long()

        # Move to device
        train_h = train_h.to(self.device)
        train_labels = train_labels.to(self.device)
        probe = probe.to(self.device)

        optimizer = torch.optim.Adam(probe.parameters(), lr=self.cfg.retrain_lr)
        probe.train()

        n = train_h.size(0)
        for _epoch in range(self.cfg.retrain_epochs):
            perm = torch.randperm(n, device=train_h.device)
            for start in range(0, n, self.cfg.retrain_batch_size):
                idx = perm[start : start + self.cfg.retrain_batch_size]
                logits = probe(train_h[idx])
                loss = F.cross_entropy(logits, train_labels[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Evaluate accuracy on the last 20% of data (simple held-out)
        probe.eval()
        split = max(1, int(0.8 * n))
        with torch.no_grad():
            eval_logits = probe(train_h[split:])
            preds = eval_logits.argmax(dim=-1)
            acc = (preds == train_labels[split:]).float().mean().item()

        return acc

    # -----------------------------------------------------------------
    # Staleness detection
    # -----------------------------------------------------------------

    def _detect_staleness(self) -> list[str]:
        """Return probe names whose accuracy dropped significantly."""
        stale: list[str] = []
        for name, history in self._accuracy_history.items():
            if len(history) < 2:
                continue
            prev_best = max(history[:-1])
            current = history[-1]
            if prev_best - current > self.cfg.staleness_threshold:
                stale.append(name)
        return stale

    def needs_retrain(self, step: int) -> bool:
        """Return True if it is time to retrain probes."""
        return step > 0 and step % self.cfg.retrain_interval == 0

    # -----------------------------------------------------------------
    # State dict helpers (for checkpointing)
    # -----------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "probes": {name: p.state_dict() for name, p in self.probes.items()},
            "accuracy_history": dict(self._accuracy_history),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, sd in state.get("probes", {}).items():
            if name in self.probes:
                self.probes[name].load_state_dict(sd)
        self._accuracy_history = state.get("accuracy_history", self._accuracy_history)
