"""Causal probe validation via latent intervention.

Tests whether concept probes detect causally relevant features by perturbing
the latent representation along probe weight directions and measuring the
resulting KL divergence in policy output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


@dataclass
class CausalValidationResult:
    """Result of causal validation for one probe.

    Attributes:
        concept_name:  Name of the concept being validated.
        kl_divergence: Mean KL divergence in the policy output after perturbation.
        is_causal:     Whether the probe exceeds the causality threshold.
        effect_size:   Normalised effect size (KL / baseline_entropy).
        p_value:       Approximate p-value from permutation test (if computed).
    """
    concept_name: str
    kl_divergence: float
    is_causal: bool
    effect_size: float = 0.0
    p_value: float = 1.0


class CausalProbeValidator:
    """Tests whether probes detect causally relevant features.

    For each concept probe, the validator:
    1. Identifies the probe's decision direction in latent space (the weight
       vector of the linear probe).
    2. Perturbs the latent representation *h* along that direction by a
       controlled magnitude.
    3. Feeds the perturbed *h* through the policy head.
    4. Measures the KL divergence between the original and perturbed policy
       distributions.
    5. If the KL divergence exceeds a threshold, the probe is deemed to
       detect a causally relevant feature.

    This distinguishes "real" concepts that influence the agent's decisions
    from correlational artifacts that probes can learn without causal import.
    """

    def __init__(
        self,
        kl_threshold: float = 0.05,
        perturbation_scale: float = 2.0,
        n_perturbations: int = 10,
        n_permutations: int = 100,
    ) -> None:
        self.kl_threshold = kl_threshold
        self.perturbation_scale = perturbation_scale
        self.n_perturbations = n_perturbations
        self.n_permutations = n_permutations

    @torch.no_grad()
    def validate(
        self,
        policy_head: nn.Module,
        probes: dict[str, nn.Linear],
        test_latents: torch.Tensor,
        encoder: Optional[nn.Module] = None,
    ) -> dict[str, CausalValidationResult]:
        """Validate all probes for causal relevance.

        Args:
            policy_head:  The bidding policy network that maps latent -> action
                          logits.
            probes:       ``{concept_name: nn.Linear}`` -- the trained concept
                          probes.  Each probe's weight vector defines the
                          direction to perturb.
            test_latents: ``(n_samples, latent_dim)`` tensor of latent
                          representations from the bidding encoder.
            encoder:      Optional encoder module (unused for the basic
                          perturbation test, but available for future
                          end-to-end causal analysis).

        Returns:
            ``{concept_name: CausalValidationResult}`` for every probe.
        """
        policy_head.eval()
        results: dict[str, CausalValidationResult] = {}

        # Original policy distribution
        original_logits = policy_head(test_latents)
        original_probs = F.softmax(original_logits, dim=-1)

        for concept_name, probe in probes.items():
            # Get the probe's weight direction (first weight row for the
            # positive class in binary probes, or the full weight matrix
            # for multi-class).
            weight = probe.weight  # (num_classes, latent_dim)

            # Use the direction of maximum variance across classes
            if weight.shape[0] == 2:
                direction = weight[1] - weight[0]  # positive vs negative
            else:
                # Use the principal direction: the weight row with largest norm
                norms = weight.norm(dim=1)
                best_class = norms.argmax()
                direction = weight[best_class]

            direction = direction / (direction.norm() + 1e-8)
            direction = direction.unsqueeze(0)  # (1, latent_dim)

            kl_values: list[float] = []

            for _ in range(self.n_perturbations):
                # Perturb along the probe direction
                magnitude = self.perturbation_scale * (
                    1.0 + 0.5 * torch.randn(test_latents.shape[0], 1,
                                              device=test_latents.device)
                )
                perturbation = magnitude * direction
                perturbed_h = test_latents + perturbation

                # Get perturbed policy distribution
                perturbed_logits = policy_head(perturbed_h)
                perturbed_probs = F.softmax(perturbed_logits, dim=-1)

                # KL divergence per sample
                kl = F.kl_div(
                    perturbed_probs.log(),
                    original_probs,
                    reduction="none",
                ).sum(dim=-1)  # (n_samples,)

                kl_values.append(float(kl.mean()))

            mean_kl = float(np.mean(kl_values))
            is_causal = mean_kl > self.kl_threshold

            # Effect size: normalise by entropy of original distribution
            entropy = -float((original_probs * original_probs.log().clamp(min=-20)).sum(dim=-1).mean())
            effect_size = mean_kl / (entropy + 1e-8)

            # Permutation test for p-value
            p_value = self._permutation_p_value(
                policy_head, test_latents, original_probs, direction, mean_kl
            )

            results[concept_name] = CausalValidationResult(
                concept_name=concept_name,
                kl_divergence=mean_kl,
                is_causal=is_causal,
                effect_size=effect_size,
                p_value=p_value,
            )

        return results

    @torch.no_grad()
    def validate_single(
        self,
        policy_head: nn.Module,
        probe: nn.Linear,
        concept_name: str,
        test_latents: torch.Tensor,
    ) -> CausalValidationResult:
        """Validate a single probe.

        Convenience method for testing one concept at a time.
        """
        results = self.validate(
            policy_head=policy_head,
            probes={concept_name: probe},
            test_latents=test_latents,
        )
        return results[concept_name]

    def rank_probes(
        self,
        results: dict[str, CausalValidationResult],
    ) -> list[tuple[str, float]]:
        """Rank probes by causal effect size (descending).

        Args:
            results: Output of :meth:`validate`.

        Returns:
            List of ``(concept_name, effect_size)`` sorted descending.
        """
        ranked = [
            (name, res.effect_size)
            for name, res in results.items()
        ]
        ranked.sort(key=lambda x: -x[1])
        return ranked

    def summary(self, results: dict[str, CausalValidationResult]) -> str:
        """Produce a human-readable summary of causal validation results.

        Args:
            results: Output of :meth:`validate`.

        Returns:
            Multi-line summary string.
        """
        lines: list[str] = []
        lines.append("Causal Probe Validation Results:")
        lines.append(f"  Threshold: KL > {self.kl_threshold}")
        lines.append("")

        causal = {n: r for n, r in results.items() if r.is_causal}
        non_causal = {n: r for n, r in results.items() if not r.is_causal}

        lines.append(f"  Causal probes ({len(causal)}):")
        for name, res in sorted(causal.items(), key=lambda x: -x[1].effect_size):
            lines.append(
                f"    {name:30s}  KL={res.kl_divergence:.4f}  "
                f"effect={res.effect_size:.3f}  p={res.p_value:.3f}"
            )

        lines.append(f"  Non-causal probes ({len(non_causal)}):")
        for name, res in sorted(non_causal.items(), key=lambda x: -x[1].kl_divergence):
            lines.append(
                f"    {name:30s}  KL={res.kl_divergence:.4f}  "
                f"effect={res.effect_size:.3f}"
            )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _permutation_p_value(
        self,
        policy_head: nn.Module,
        test_latents: torch.Tensor,
        original_probs: torch.Tensor,
        direction: torch.Tensor,
        observed_kl: float,
    ) -> float:
        """Estimate p-value by permuting the perturbation direction.

        If the observed KL is not significantly larger than what you get
        from random directions, the probe is not causal.
        """
        n_exceed = 0
        latent_dim = test_latents.shape[1]

        for _ in range(self.n_permutations):
            # Random direction (same norm as the probe direction)
            rand_dir = torch.randn(1, latent_dim, device=test_latents.device)
            rand_dir = rand_dir / (rand_dir.norm() + 1e-8)

            magnitude = self.perturbation_scale
            perturbed = test_latents + magnitude * rand_dir
            perturbed_logits = policy_head(perturbed)
            perturbed_probs = F.softmax(perturbed_logits, dim=-1)

            kl = F.kl_div(
                perturbed_probs.log(), original_probs, reduction="none"
            ).sum(dim=-1).mean()

            if float(kl) >= observed_kl:
                n_exceed += 1

        return (n_exceed + 1) / (self.n_permutations + 1)
