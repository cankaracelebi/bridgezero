"""Neural convention detector: classifies auction sequences into conventions."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.bidding.concepts import NUM_CONVENTIONS, CONVENTION_NAMES


class ConventionDetector(nn.Module):
    """Small network that predicts which convention is active.

    Trained jointly with concept probes.  The detector takes an auction
    sequence embedding (from the bidding encoder's latent space) and produces
    a probability distribution over ~30 convention classes.

    Architecture:
        latent_dim  ->  hidden_dim  ->  hidden_dim  ->  num_conventions
        with LayerNorm and GELU activations.

    Attributes:
        num_conventions: Number of convention classes.
        convention_names: List of convention name strings for each class.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 128,
        num_conventions: int = NUM_CONVENTIONS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_conventions = num_conventions
        self.convention_names = list(CONVENTION_NAMES)

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_conventions),
        )

        # Learnable temperature for calibrated probabilities
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, latent_h: torch.Tensor) -> torch.Tensor:
        """Produce convention logits from the bidding encoder's latent.

        Args:
            latent_h: ``(batch, latent_dim)`` latent representation from
                      the bidding encoder at the current auction step.

        Returns:
            ``(batch, num_conventions)`` logits (unnormalized log-probs).
        """
        logits = self.net(latent_h)
        return logits / self.temperature.clamp(min=0.1)

    def predict(self, latent_h: torch.Tensor) -> tuple[list[int], list[float]]:
        """Return predicted convention ids and their probabilities.

        Args:
            latent_h: ``(batch, latent_dim)`` tensor.

        Returns:
            A tuple ``(predicted_ids, confidences)`` where each list has
            length ``batch``.
        """
        with torch.no_grad():
            logits = self.forward(latent_h)
            probs = F.softmax(logits, dim=-1)
            top_probs, top_ids = probs.max(dim=-1)
            return top_ids.tolist(), top_probs.tolist()

    def predict_top_k(
        self, latent_h: torch.Tensor, k: int = 3
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return top-k convention predictions with probabilities.

        Args:
            latent_h: ``(batch, latent_dim)`` tensor.
            k:        Number of top predictions to return.

        Returns:
            ``(top_k_ids, top_k_probs)`` each of shape ``(batch, k)``.
        """
        with torch.no_grad():
            logits = self.forward(latent_h)
            probs = F.softmax(logits, dim=-1)
            top_probs, top_ids = probs.topk(k, dim=-1)
            return top_ids, top_probs

    def convention_name(self, convention_id: int) -> str:
        """Look up the human-readable name for a convention id."""
        if 0 <= convention_id < len(self.convention_names):
            return self.convention_names[convention_id]
        return f"unknown_{convention_id}"

    def compute_loss(
        self,
        latent_h: torch.Tensor,
        target_ids: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-entropy loss for convention classification.

        Args:
            latent_h:   ``(batch, latent_dim)`` latent vectors.
            target_ids: ``(batch,)`` integer convention labels.
            weight:     Optional ``(num_conventions,)`` class weights for
                        handling class imbalance.

        Returns:
            Scalar loss tensor.
        """
        logits = self.forward(latent_h)
        return F.cross_entropy(logits, target_ids, weight=weight)

    def calibrate_temperature(
        self,
        val_latents: torch.Tensor,
        val_labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ) -> float:
        """Post-hoc temperature scaling on a validation set.

        Optimises ``self.temperature`` to minimise NLL on ``val_labels``.
        Returns the final temperature value.
        """
        self.temperature.requires_grad_(True)
        optimiser = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        with torch.no_grad():
            raw_logits = self.net(val_latents)

        def closure():
            optimiser.zero_grad()
            scaled = raw_logits / self.temperature.clamp(min=0.1)
            loss = F.cross_entropy(scaled, val_labels)
            loss.backward()
            return loss

        optimiser.step(closure)
        self.temperature.requires_grad_(False)
        return self.temperature.item()
