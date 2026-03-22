"""Concept probes: observational classifiers on the latent representation.

Each probe is a small classifier head that reads the bidding network's latent
vector ``h`` through a **stop-gradient** barrier.  This means probes can learn
to decode what information the network happens to encode, but their loss
gradients never flow back into the encoder -- the representation is driven
purely by the policy and value objectives.

Probe architecture
------------------
* Simple concepts (binary flags, small class counts): ``Linear(d_model, C)``
* Complex concepts (``convention_id`` with 30 classes): ``MLP(d_model -> 128 -> C)``

The threshold between "simple" and "complex" is ``num_classes >= 10``.

Training
--------
``ConceptProbes.compute_loss()`` aggregates per-probe cross-entropy losses
and returns a single scalar.  During joint training this scalar is added to
the total loss but, because ``h`` is detached, it only updates probe weights.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.bidding.concepts import CONCEPT_DEFS, NUM_CONCEPTS, ConceptDef

# Threshold: concepts with >= this many classes get a two-layer MLP probe.
_MLP_CLASS_THRESHOLD = 10


# ---------------------------------------------------------------------------
# Individual probe heads
# ---------------------------------------------------------------------------

def _make_probe_head(d_model: int, num_classes: int) -> nn.Module:
    """Create a single probe head (Linear or small MLP)."""
    if num_classes >= _MLP_CLASS_THRESHOLD:
        return nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )
    return nn.Linear(d_model, num_classes)


# ---------------------------------------------------------------------------
# ConceptProbes
# ---------------------------------------------------------------------------

class ConceptProbes(nn.Module):
    """Collection of ~60 small classifier probes that observe the latent ``h``.

    All probes share the same input -- ``h.detach()`` -- so gradient never
    flows back through the encoder.

    Parameters
    ----------
    d_model : int
        Dimension of the latent vector produced by the bidding network.
    concept_defs : list[ConceptDef] | None
        List of concept definitions.  Defaults to ``CONCEPT_DEFS``.

    Attributes
    ----------
    probe_names : list[str]
        Ordered names of all probes (same order as ``concept_defs``).
    heads : nn.ModuleDict
        Mapping from concept name to its classifier head.
    """

    def __init__(
        self,
        d_model: int = 512,
        concept_defs: list[ConceptDef] | None = None,
    ):
        super().__init__()
        self.concept_defs = concept_defs or list(CONCEPT_DEFS)
        self.probe_names: list[str] = [c.name for c in self.concept_defs]

        # Build one head per concept
        self.heads = nn.ModuleDict()
        for cdef in self.concept_defs:
            self.heads[cdef.name] = _make_probe_head(d_model, cdef.num_classes)

        # Store class counts for loss / metrics
        self._num_classes: dict[str, int] = {
            c.name: c.num_classes for c in self.concept_defs
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run all probes on the detached latent vector.

        Parameters
        ----------
        h : FloatTensor, shape ``(B, d_model)``
            Latent representation from the bidding network.  **Will be
            detached inside this method** so callers need not do it themselves.

        Returns
        -------
        dict[str, Tensor]
            Mapping ``concept_name -> logits`` with shape ``(B, num_classes)``.
        """
        h_detached = h.detach()  # STOP GRADIENT -- critical design choice
        return {name: head(h_detached) for name, head in self.heads.items()}

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        weights: Optional[dict[str, float]] = None,
    ) -> torch.Tensor:
        """Compute the aggregate cross-entropy loss over all available probes.

        Parameters
        ----------
        predictions : dict[str, Tensor]
            Output of ``forward()`` -- logits per concept.
        targets : dict[str, Tensor]
            Ground-truth class labels per concept.  Shape ``(B,)`` of dtype
            ``long``.  Only concepts present in *targets* contribute to the
            loss (so bid-meaning labels can be omitted when unavailable).
        weights : dict[str, float] | None
            Optional per-concept loss multipliers.  Missing keys default to 1.0.

        Returns
        -------
        Tensor
            Scalar loss (mean over concepts, mean over batch).
        """
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        n_active = 0

        for name in self.probe_names:
            if name not in targets:
                continue
            pred = predictions[name]       # (B, C)
            tgt = targets[name]            # (B,)
            if tgt.numel() == 0:
                continue

            w = 1.0 if weights is None else weights.get(name, 1.0)
            loss = F.cross_entropy(pred, tgt, reduction="mean")
            total_loss = total_loss + w * loss
            n_active += 1

        if n_active > 0:
            total_loss = total_loss / n_active

        return total_loss

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_accuracy(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """Compute per-probe classification accuracy.

        Parameters
        ----------
        predictions : dict[str, Tensor]
            Output of ``forward()``.
        targets : dict[str, Tensor]
            Ground-truth labels.  Only present keys are evaluated.

        Returns
        -------
        dict[str, float]
            Accuracy (0-1) for each concept that has both a prediction and a target.
        """
        accs: dict[str, float] = {}
        for name in self.probe_names:
            if name not in targets:
                continue
            pred = predictions[name]  # (B, C)
            tgt = targets[name]       # (B,)
            if tgt.numel() == 0:
                continue
            pred_class = pred.argmax(dim=-1)  # (B,)
            accs[name] = (pred_class == tgt).float().mean().item()
        return accs

    @torch.no_grad()
    def get_mean_accuracy(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> float:
        """Average accuracy across all active probes."""
        accs = self.get_accuracy(predictions, targets)
        if not accs:
            return 0.0
        return sum(accs.values()) / len(accs)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        """Total trainable parameters across all probes."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def probe_summary(self) -> list[dict[str, object]]:
        """Return a summary list with name, num_classes, and param count per probe."""
        summary = []
        for cdef in self.concept_defs:
            head = self.heads[cdef.name]
            n_params = sum(p.numel() for p in head.parameters())
            summary.append({
                "name": cdef.name,
                "num_classes": cdef.num_classes,
                "category": cdef.category,
                "params": n_params,
                "type": "mlp" if cdef.num_classes >= _MLP_CLASS_THRESHOLD else "linear",
            })
        return summary
