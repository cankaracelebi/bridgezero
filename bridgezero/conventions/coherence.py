"""Partnership coherence measurement for conventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CoherenceResult:
    """Result of a coherence measurement.

    Attributes:
        score:       Overall coherence score in [0, 1].
        mi:          Mutual information between bidder and partner probes.
        consistency: Symmetric consistency score.
        ablation:    Ablation test score (policy change when convention is
                     removed).
        details:     Per-concept coherence breakdown.
    """
    score: float
    mi: float = 0.0
    consistency: float = 0.0
    ablation: float = 0.0
    details: dict[str, float] = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


class CoherenceMeasurer:
    """Measures whether both partners understand a convention.

    A convention is coherent when:
    1. The bidder's probe activations predict what hand features the partner
       will infer (high mutual information).
    2. Both partners use the convention consistently in similar situations
       (symmetric consistency).
    3. Removing the convention from the system measurably hurts performance
       (positive ablation delta).

    All three dimensions are combined into a single coherence score.
    """

    def __init__(
        self,
        mi_weight: float = 0.4,
        consistency_weight: float = 0.4,
        ablation_weight: float = 0.2,
        n_bins: int = 8,
    ) -> None:
        self.mi_weight = mi_weight
        self.consistency_weight = consistency_weight
        self.ablation_weight = ablation_weight
        self.n_bins = n_bins

    # ------------------------------------------------------------------
    # Mutual information
    # ------------------------------------------------------------------

    def mutual_information(
        self,
        bidder_probes: np.ndarray,
        partner_response_probes: np.ndarray,
    ) -> float:
        """Estimate normalised mutual information between bidder and partner probe vectors.

        Args:
            bidder_probes:           ``(n_samples, n_concepts)`` probe predictions
                                     from the bidder at the time they made the
                                     conventional bid.
            partner_response_probes: ``(n_samples, n_concepts)`` probe predictions
                                     from the partner when they chose their response.

        Returns:
            Normalised MI in [0, 1].  Higher means the partner correctly
            infers more about the bidder's hand through the convention.
        """
        if bidder_probes.shape[0] < 10:
            return 0.0

        n_samples, n_concepts = bidder_probes.shape
        total_mi = 0.0
        total_h = 0.0  # for normalisation

        for c in range(n_concepts):
            x = bidder_probes[:, c].astype(int)
            y = partner_response_probes[:, c].astype(int)

            mi, hx, hy = self._mi_discrete(x, y)
            total_mi += mi
            total_h += 0.5 * (hx + hy) if (hx + hy) > 0 else 0.0

        if total_h == 0:
            return 0.0
        return float(np.clip(total_mi / total_h, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Symmetric consistency
    # ------------------------------------------------------------------

    def symmetric_consistency(
        self,
        convention_name: str,
        bidder_records: list[dict],
        partner_records: list[dict],
    ) -> float:
        """Measure whether both partners apply the convention in the same situations.

        Args:
            convention_name: Name of the convention being tested.
            bidder_records:  List of dicts, each with keys ``"auction_prefix"``
                             (list of ints) and ``"hand_features"`` (dict of
                             concept -> value).  These are situations where
                             the first partner used the convention.
            partner_records: Same format, situations where the second partner
                             used the convention.

        Returns:
            Consistency in [0, 1].  1.0 means both partners use the convention
            in identical hand-feature distributions.
        """
        if not bidder_records or not partner_records:
            return 0.0

        # Get common concept keys
        all_keys = set()
        for rec in bidder_records:
            all_keys.update(rec.get("hand_features", {}).keys())
        for rec in partner_records:
            all_keys.update(rec.get("hand_features", {}).keys())

        if not all_keys:
            return 0.0

        concept_similarities: list[float] = []
        for key in sorted(all_keys):
            bidder_vals = [
                rec.get("hand_features", {}).get(key, 0) for rec in bidder_records
            ]
            partner_vals = [
                rec.get("hand_features", {}).get(key, 0) for rec in partner_records
            ]

            sim = self._distribution_similarity(bidder_vals, partner_vals)
            concept_similarities.append(sim)

        return float(np.mean(concept_similarities))

    # ------------------------------------------------------------------
    # Ablation test
    # ------------------------------------------------------------------

    def ablation_test(
        self,
        convention_name: str,
        policy_scores_with: np.ndarray,
        policy_scores_without: np.ndarray,
    ) -> float:
        """Measure how much removing a convention hurts partnership performance.

        Args:
            convention_name:       Name of the convention.
            policy_scores_with:    ``(n_deals,)`` array of IMP scores when the
                                   convention is available.
            policy_scores_without: ``(n_deals,)`` array of IMP scores when the
                                   convention is ablated (bids that would use
                                   the convention are replaced with the
                                   next-best alternative).

        Returns:
            Normalised ablation score in [0, 1].  Higher means the convention
            is more useful (bigger performance drop when removed).
        """
        if len(policy_scores_with) < 10:
            return 0.0

        diff = policy_scores_with - policy_scores_without
        mean_diff = float(np.mean(diff))

        # Normalise: map IMP difference to [0, 1]
        # A mean difference of +2 IMPs or more -> full utility
        normalised = float(np.clip(mean_diff / 2.0, 0.0, 1.0))
        return normalised

    # ------------------------------------------------------------------
    # Combined score
    # ------------------------------------------------------------------

    def measure(
        self,
        bidder_probes: Optional[np.ndarray] = None,
        partner_probes: Optional[np.ndarray] = None,
        bidder_records: Optional[list[dict]] = None,
        partner_records: Optional[list[dict]] = None,
        scores_with: Optional[np.ndarray] = None,
        scores_without: Optional[np.ndarray] = None,
        convention_name: str = "",
    ) -> CoherenceResult:
        """Compute the combined coherence score.

        Any of the three dimensions can be omitted; their weight is
        redistributed to the remaining dimensions.
        """
        mi = 0.0
        consistency = 0.0
        ablation = 0.0
        weights = []
        values = []
        details: dict[str, float] = {}

        if bidder_probes is not None and partner_probes is not None:
            mi = self.mutual_information(bidder_probes, partner_probes)
            weights.append(self.mi_weight)
            values.append(mi)
            details["mutual_information"] = mi

        if bidder_records is not None and partner_records is not None:
            consistency = self.symmetric_consistency(
                convention_name, bidder_records, partner_records
            )
            weights.append(self.consistency_weight)
            values.append(consistency)
            details["symmetric_consistency"] = consistency

        if scores_with is not None and scores_without is not None:
            ablation = self.ablation_test(convention_name, scores_with, scores_without)
            weights.append(self.ablation_weight)
            values.append(ablation)
            details["ablation"] = ablation

        if not weights:
            return CoherenceResult(score=0.0, details=details)

        total_weight = sum(weights)
        score = sum(w * v for w, v in zip(weights, values)) / total_weight

        return CoherenceResult(
            score=score,
            mi=mi,
            consistency=consistency,
            ablation=ablation,
            details=details,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _mi_discrete(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[float, float, float]:
        """Mutual information for discrete arrays x, y.

        Returns (MI, H(X), H(Y)).
        """
        n = len(x)
        if n == 0:
            return 0.0, 0.0, 0.0

        # Joint counts
        joint: dict[tuple[int, int], int] = {}
        x_counts: dict[int, int] = {}
        y_counts: dict[int, int] = {}
        for xi, yi in zip(x, y):
            joint[(xi, yi)] = joint.get((xi, yi), 0) + 1
            x_counts[xi] = x_counts.get(xi, 0) + 1
            y_counts[yi] = y_counts.get(yi, 0) + 1

        mi = 0.0
        for (xi, yi), count in joint.items():
            p_xy = count / n
            p_x = x_counts[xi] / n
            p_y = y_counts[yi] / n
            if p_xy > 0 and p_x > 0 and p_y > 0:
                mi += p_xy * np.log(p_xy / (p_x * p_y))

        hx = -sum((c / n) * np.log(c / n) for c in x_counts.values() if c > 0)
        hy = -sum((c / n) * np.log(c / n) for c in y_counts.values() if c > 0)

        return float(mi), float(hx), float(hy)

    def _distribution_similarity(
        self, vals_a: list, vals_b: list
    ) -> float:
        """Compare two discrete distributions using histogram overlap.

        Returns similarity in [0, 1].
        """
        all_vals = set(vals_a) | set(vals_b)
        if not all_vals:
            return 1.0

        n_a = len(vals_a) if vals_a else 1
        n_b = len(vals_b) if vals_b else 1

        overlap = 0.0
        for v in all_vals:
            p_a = vals_a.count(v) / n_a
            p_b = vals_b.count(v) / n_b
            overlap += min(p_a, p_b)

        return float(overlap)
