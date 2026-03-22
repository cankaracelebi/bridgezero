"""Explanation confidence scoring."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Confidence tiers
# ---------------------------------------------------------------------------

class ConfidenceTier(Enum):
    """Discrete confidence level for explanations."""
    HIGH = "high"           # >90% -- stated as fact
    MEDIUM = "medium"       # 70-90% -- hedged language
    LOW = "low"             # 40-70% -- honest uncertainty
    UNKNOWN = "unknown"     # <40% -- trigger convention mining

    @property
    def hedge_prefix(self) -> str:
        """Return a hedging phrase appropriate for the tier."""
        return {
            ConfidenceTier.HIGH: "",
            ConfidenceTier.MEDIUM: "Likely: ",
            ConfidenceTier.LOW: "Possibly: ",
            ConfidenceTier.UNKNOWN: "Uncertain: ",
        }[self]


@dataclass
class ConfidenceScore:
    """Detailed confidence breakdown.

    Attributes:
        overall:            Combined confidence score in [0, 1].
        tier:               Discrete confidence tier.
        probe_confidence:   Mean confidence of the concept probes.
        convention_match:   Confidence that a convention was correctly identified.
        consistency:        Internal consistency among probes.
        n_probes_used:      Number of probes that contributed.
        details:            Per-component breakdown.
    """
    overall: float
    tier: ConfidenceTier
    probe_confidence: float = 0.0
    convention_match: float = 0.0
    consistency: float = 0.0
    n_probes_used: int = 0
    details: dict[str, float] = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class ConfidenceScorer:
    """Computes confidence tiers for explanations.

    The confidence score combines three signals:
    1. **Probe confidence**: mean softmax probability of the chosen class
       across all concept probes used in the explanation.
    2. **Convention match**: how strongly the convention detector's top
       prediction matches the registry lookup.
    3. **Internal consistency**: whether the probe readings are mutually
       consistent (e.g., "balanced" + "no void" is consistent;
       "balanced" + "void" is not).

    The weighted sum is mapped to a confidence tier:
        High    (>0.90): stated as fact
        Medium  (0.70 - 0.90): hedged language
        Low     (0.40 - 0.70): honest uncertainty
        Unknown (<0.40): triggers convention mining
    """

    def __init__(
        self,
        probe_weight: float = 0.4,
        convention_weight: float = 0.35,
        consistency_weight: float = 0.25,
        high_threshold: float = 0.90,
        medium_threshold: float = 0.70,
        low_threshold: float = 0.40,
    ) -> None:
        self.probe_weight = probe_weight
        self.convention_weight = convention_weight
        self.consistency_weight = consistency_weight
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.low_threshold = low_threshold

    def score(
        self,
        probe_confidences: list[float],
        convention_match_confidence: float = 0.0,
        probe_readings: Optional[dict] = None,
    ) -> ConfidenceScore:
        """Compute the confidence score for an explanation.

        Args:
            probe_confidences:          List of per-probe confidence values
                                        (softmax probabilities).
            convention_match_confidence: Confidence from the convention
                                        detector (0-1).
            probe_readings:             Optional dict of ConceptReading objects
                                        for consistency checking.

        Returns:
            A ConfidenceScore with tier and breakdown.
        """
        # 1. Probe confidence
        if probe_confidences:
            probe_conf = float(np.mean(probe_confidences))
        else:
            probe_conf = 0.0

        # 2. Convention match confidence (already a scalar)
        conv_conf = convention_match_confidence

        # 3. Internal consistency
        consistency = self._check_consistency(probe_readings)

        # Weighted combination
        total_weight = 0.0
        weighted_sum = 0.0

        if probe_confidences:
            weighted_sum += self.probe_weight * probe_conf
            total_weight += self.probe_weight

        if conv_conf > 0:
            weighted_sum += self.convention_weight * conv_conf
            total_weight += self.convention_weight

        if probe_readings:
            weighted_sum += self.consistency_weight * consistency
            total_weight += self.consistency_weight

        overall = weighted_sum / total_weight if total_weight > 0 else 0.0
        overall = float(np.clip(overall, 0.0, 1.0))

        tier = self._classify_tier(overall)

        return ConfidenceScore(
            overall=overall,
            tier=tier,
            probe_confidence=probe_conf,
            convention_match=conv_conf,
            consistency=consistency,
            n_probes_used=len(probe_confidences),
            details={
                "probe_confidence": probe_conf,
                "convention_match": conv_conf,
                "consistency": consistency,
            },
        )

    def classify_tier(self, confidence: float) -> ConfidenceTier:
        """Classify a raw confidence value into a tier."""
        return self._classify_tier(confidence)

    def hedge_text(self, text: str, tier: ConfidenceTier) -> str:
        """Apply appropriate hedging language based on the confidence tier.

        Args:
            text: The base explanation text.
            tier: The confidence tier.

        Returns:
            The text with hedging prefix applied.
        """
        prefix = tier.hedge_prefix
        if not prefix:
            return text
        # Don't double-prefix
        if text.startswith(prefix):
            return text
        return f"{prefix}{text}"

    # ------------------------------------------------------------------
    # Consistency checks
    # ------------------------------------------------------------------

    def _check_consistency(self, probe_readings: Optional[dict]) -> float:
        """Check internal consistency of probe readings.

        Returns a score in [0, 1] where 1.0 means fully consistent.
        """
        if not probe_readings:
            return 0.5  # neutral when no data

        penalties: list[float] = []

        # Rule 1: balanced + void is inconsistent
        bal = self._reading_value(probe_readings, "is_balanced")
        void = self._reading_value(probe_readings, "has_void")
        if bal == 1 and void == 1:
            penalties.append(0.3)

        # Rule 2: balanced + singleton is inconsistent
        sing = self._reading_value(probe_readings, "has_singleton")
        if bal == 1 and sing == 1:
            penalties.append(0.2)

        # Rule 3: one-suited + two-suited is inconsistent
        one = self._reading_value(probe_readings, "is_one_suited")
        two = self._reading_value(probe_readings, "is_two_suited")
        if one == 1 and two == 1:
            penalties.append(0.2)

        # Rule 4: HCP and total points should be compatible
        hcp_val = self._reading_value(probe_readings, "hcp_range")
        tp_val = self._reading_value(probe_readings, "total_points")
        if hcp_val is not None and tp_val is not None:
            if abs(hcp_val - tp_val) > 3:
                penalties.append(0.15)

        # Rule 5: very high HCP + preemptive is inconsistent
        is_preempt = self._reading_value(probe_readings, "is_preemptive")
        if hcp_val is not None and hcp_val >= 6 and is_preempt == 1:
            penalties.append(0.2)

        # Rule 6: ace count should be compatible with HCP
        aces = self._reading_value(probe_readings, "ace_count")
        if aces is not None and hcp_val is not None:
            # 4 aces = 16 HCP from aces alone, so low HCP with 4 aces is odd
            if aces == 4 and hcp_val <= 2:
                penalties.append(0.15)

        total_penalty = min(sum(penalties), 1.0)
        return 1.0 - total_penalty

    @staticmethod
    def _reading_value(readings: dict, name: str) -> Optional[int]:
        """Extract integer value from a reading dict."""
        r = readings.get(name)
        if r is None:
            return None
        if hasattr(r, "value"):
            return r.value
        if isinstance(r, (int, float)):
            return int(r)
        return None

    def _classify_tier(self, score: float) -> ConfidenceTier:
        """Map a numeric confidence to a tier."""
        if score >= self.high_threshold:
            return ConfidenceTier.HIGH
        if score >= self.medium_threshold:
            return ConfidenceTier.MEDIUM
        if score >= self.low_threshold:
            return ConfidenceTier.LOW
        return ConfidenceTier.UNKNOWN
