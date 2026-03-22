"""Convention drift detection and relabeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from bridgezero.conventions.convention import Convention, HandConstraints
from bridgezero.engine.types import Suit


@dataclass
class DriftReport:
    """Report from a drift analysis.

    Attributes:
        convention_name: Name of the convention analysed.
        consistency:     Consistency score in [0, 1].
        kl_divergence:   KL divergence from the baseline distribution.
        drifted:         Whether the convention has drifted beyond threshold.
        old_description: Original description (if drifted).
        new_description: Updated description (if drifted).
        details:         Per-concept drift information.
    """
    convention_name: str
    consistency: float
    kl_divergence: float
    drifted: bool
    old_description: str = ""
    new_description: str = ""
    details: dict[str, float] = field(default_factory=dict)


class DriftDetector:
    """Detects when convention meanings shift during self-play.

    As the neural agent trains through self-play, the effective meaning of
    bids can drift from their seeded definitions.  This module monitors
    whether the hands that accompany a convention still match the original
    constraints, and flags conventions whose meaning has shifted.

    Drift is measured along two axes:
        1. **Consistency**: fraction of hands that still satisfy the original
           HandConstraints.
        2. **KL divergence**: how much the current feature distributions
           (HCP, suit lengths, etc.) have diverged from the baseline
           distribution at seeding time.

    When drift exceeds the configured thresholds the convention is either
    relabeled (description updated) or retired.
    """

    def __init__(
        self,
        consistency_threshold: float = 0.6,
        kl_threshold: float = 1.0,
        relabel_kl_threshold: float = 2.0,
    ) -> None:
        self.consistency_threshold = consistency_threshold
        self.kl_threshold = kl_threshold
        self.relabel_kl_threshold = relabel_kl_threshold

        # Baseline distributions stored per convention
        self._baselines: dict[str, dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------------
    # Baseline management
    # ------------------------------------------------------------------

    def set_baseline(
        self,
        convention_name: str,
        baseline_features: dict[str, np.ndarray],
    ) -> None:
        """Store baseline feature distributions for a convention.

        Args:
            convention_name:   Name of the convention.
            baseline_features: Dict mapping feature name (e.g. ``"hcp"``,
                               ``"spades_length"``) to a 1-D array of
                               observed values from the seeded definition.
        """
        self._baselines[convention_name] = {
            k: v.copy() for k, v in baseline_features.items()
        }

    # ------------------------------------------------------------------
    # Consistency check
    # ------------------------------------------------------------------

    def check_consistency(
        self,
        convention: Convention,
        probe_preds: list[dict[str, int]],
        actual_hands_hcp: list[int],
        actual_hands_lengths: list[tuple[int, int, int, int]],
        actual_hands_balanced: list[bool],
    ) -> float:
        """Measure what fraction of current uses still satisfy the convention's constraints.

        Args:
            convention:            The convention to check.
            probe_preds:           List of probe prediction dicts (one per usage).
            actual_hands_hcp:      HCP for each hand that used the convention.
            actual_hands_lengths:  ``(C, D, H, S)`` suit lengths for each hand.
            actual_hands_balanced: Whether each hand is balanced.

        Returns:
            Fraction in [0, 1] of usages that match the original constraints.
        """
        if not actual_hands_hcp:
            return 1.0

        hc = convention.hand_constraints
        n_total = len(actual_hands_hcp)
        n_match = 0

        for hcp, lengths, balanced in zip(
            actual_hands_hcp, actual_hands_lengths, actual_hands_balanced
        ):
            if hcp < hc.min_hcp or hcp > hc.max_hcp:
                continue

            length_ok = True
            for suit, min_len in hc.min_length.items():
                if lengths[suit.value] < min_len:
                    length_ok = False
                    break
            if not length_ok:
                continue

            for suit, max_len in hc.max_length.items():
                if lengths[suit.value] > max_len:
                    length_ok = False
                    break
            if not length_ok:
                continue

            if hc.balanced is not None:
                if hc.balanced and not balanced:
                    continue
                if not hc.balanced and balanced:
                    continue

            n_match += 1

        return n_match / n_total

    # ------------------------------------------------------------------
    # KL divergence
    # ------------------------------------------------------------------

    def compute_kl_divergence(
        self,
        current_dist: np.ndarray,
        baseline_dist: np.ndarray,
        n_bins: int = 20,
    ) -> float:
        """Compute KL(current || baseline) for continuous feature arrays.

        Both inputs are 1-D arrays of observed feature values.  They are
        binned into histograms before computing the divergence.

        Args:
            current_dist:  Current observed values.
            baseline_dist: Baseline values from seeding time.
            n_bins:        Number of histogram bins.

        Returns:
            KL divergence (nats).  Returns 0.0 if inputs are empty.
        """
        if len(current_dist) < 2 or len(baseline_dist) < 2:
            return 0.0

        lo = min(float(current_dist.min()), float(baseline_dist.min()))
        hi = max(float(current_dist.max()), float(baseline_dist.max()))
        if hi == lo:
            return 0.0

        bins = np.linspace(lo, hi, n_bins + 1)
        eps = 1e-8

        p_counts, _ = np.histogram(current_dist, bins=bins)
        q_counts, _ = np.histogram(baseline_dist, bins=bins)

        p = p_counts.astype(np.float64) / p_counts.sum()
        q = q_counts.astype(np.float64) / q_counts.sum()

        # Smooth to avoid log(0)
        p = p + eps
        q = q + eps
        p = p / p.sum()
        q = q / q.sum()

        kl = float(np.sum(p * np.log(p / q)))
        return max(kl, 0.0)

    # ------------------------------------------------------------------
    # Full drift check
    # ------------------------------------------------------------------

    def check_drift(
        self,
        convention: Convention,
        current_features: dict[str, np.ndarray],
        probe_preds: Optional[list[dict[str, int]]] = None,
        actual_hands_hcp: Optional[list[int]] = None,
        actual_hands_lengths: Optional[list[tuple[int, int, int, int]]] = None,
        actual_hands_balanced: Optional[list[bool]] = None,
    ) -> DriftReport:
        """Run the full drift analysis for a convention.

        Args:
            convention:       The convention to check.
            current_features: Dict mapping feature names to arrays of current
                              observed values.
            probe_preds:      (Optional) probe prediction dicts.
            actual_hands_*:   (Optional) hand data for consistency check.

        Returns:
            A DriftReport with consistency, KL divergence, and whether the
            convention has drifted.
        """
        # Consistency
        consistency = 1.0
        if actual_hands_hcp is not None and actual_hands_lengths is not None and actual_hands_balanced is not None:
            consistency = self.check_consistency(
                convention,
                probe_preds or [],
                actual_hands_hcp,
                actual_hands_lengths,
                actual_hands_balanced,
            )

        # KL divergence across features
        baseline = self._baselines.get(convention.name, {})
        kl_per_feature: dict[str, float] = {}
        total_kl = 0.0
        n_features = 0

        for feat_name, current_vals in current_features.items():
            if feat_name in baseline:
                kl = self.compute_kl_divergence(current_vals, baseline[feat_name])
                kl_per_feature[feat_name] = kl
                total_kl += kl
                n_features += 1

        mean_kl = total_kl / n_features if n_features > 0 else 0.0

        drifted = (
            consistency < self.consistency_threshold
            or mean_kl > self.kl_threshold
        )

        report = DriftReport(
            convention_name=convention.name,
            consistency=consistency,
            kl_divergence=mean_kl,
            drifted=drifted,
            old_description=convention.description,
            details=kl_per_feature,
        )

        return report

    # ------------------------------------------------------------------
    # Relabeling
    # ------------------------------------------------------------------

    def relabel_if_drifted(
        self,
        convention: Convention,
        current_features: dict[str, np.ndarray],
        probe_preds: Optional[list[dict[str, int]]] = None,
        actual_hands_hcp: Optional[list[int]] = None,
        actual_hands_lengths: Optional[list[tuple[int, int, int, int]]] = None,
        actual_hands_balanced: Optional[list[bool]] = None,
    ) -> Optional[Convention]:
        """If the convention has drifted, return an updated version.

        Returns None if the convention has not drifted (no relabeling needed).
        If drift is detected but recoverable, returns a new Convention with
        updated hand constraints and description.  If drift is extreme
        (KL > relabel_kl_threshold), returns None to signal the convention
        should be retired.
        """
        report = self.check_drift(
            convention,
            current_features,
            probe_preds,
            actual_hands_hcp,
            actual_hands_lengths,
            actual_hands_balanced,
        )

        if not report.drifted:
            return None

        # Extreme drift: signal retirement
        if report.kl_divergence > self.relabel_kl_threshold:
            return None

        # Moderate drift: update constraints from current data
        new_constraints = self._infer_constraints(current_features)
        new_desc = self._build_description(convention.name, new_constraints, current_features)

        updated = Convention(
            name=convention.name,
            description=new_desc,
            trigger_pattern=convention.trigger_pattern,
            bid_meanings=convention.bid_meanings,
            hand_constraints=new_constraints,
            responses=convention.responses,
            alertable=convention.alertable,
            source=convention.source,
            priority=convention.priority,
        )

        report.new_description = new_desc
        return updated

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_constraints(features: dict[str, np.ndarray]) -> HandConstraints:
        """Infer HandConstraints from observed feature distributions.

        Uses the 10th and 90th percentiles of each feature.
        """
        min_hcp = 0
        max_hcp = 40
        min_lengths: dict[Suit, int] = {}
        balanced: Optional[bool] = None

        if "hcp" in features and len(features["hcp"]) > 0:
            hcp_arr = features["hcp"]
            min_hcp = max(0, int(np.percentile(hcp_arr, 10)))
            max_hcp = min(40, int(np.percentile(hcp_arr, 90)))

        suit_map = {
            "clubs_length": Suit.CLUBS,
            "diamonds_length": Suit.DIAMONDS,
            "hearts_length": Suit.HEARTS,
            "spades_length": Suit.SPADES,
        }
        for feat_name, suit in suit_map.items():
            if feat_name in features and len(features[feat_name]) > 0:
                p10 = np.percentile(features[feat_name], 10)
                if p10 >= 4:
                    min_lengths[suit] = int(p10)

        if "balanced" in features and len(features["balanced"]) > 0:
            bal_frac = float(np.mean(features["balanced"]))
            if bal_frac > 0.8:
                balanced = True
            elif bal_frac < 0.2:
                balanced = False

        return HandConstraints(
            min_hcp=min_hcp,
            max_hcp=max_hcp,
            min_length=min_lengths,
            balanced=balanced,
        )

    @staticmethod
    def _build_description(
        name: str,
        constraints: HandConstraints,
        features: dict[str, np.ndarray],
    ) -> str:
        """Build a new description string from inferred constraints."""
        parts: list[str] = [f"{name} (relabeled):"]
        parts.append(constraints.describe())

        if "hcp" in features and len(features["hcp"]) > 0:
            mean_hcp = float(np.mean(features["hcp"]))
            parts.append(f"(mean {mean_hcp:.1f} HCP)")

        return " ".join(parts)
