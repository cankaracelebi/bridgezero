"""Auto-generate natural language descriptions for emergent conventions."""

from __future__ import annotations

from typing import Optional

import numpy as np

from bridgezero.conventions.convention import Convention
from bridgezero.conventions.registry import ConventionRegistry
from bridgezero.engine.types import Suit


# ---------------------------------------------------------------------------
# Probe-to-concept vocabulary
# ---------------------------------------------------------------------------

_SUIT_NAMES = {
    Suit.CLUBS: "clubs",
    Suit.DIAMONDS: "diamonds",
    Suit.HEARTS: "hearts",
    Suit.SPADES: "spades",
}

_HCP_RANGES = [
    (0, 5, "very weak"),
    (6, 9, "weak"),
    (10, 12, "invitational strength"),
    (13, 15, "opening strength"),
    (16, 18, "strong"),
    (19, 21, "very strong"),
    (22, 40, "game-forcing strength"),
]

_SHAPE_LABELS = {
    "balanced": "balanced",
    "semi_balanced": "semi-balanced",
    "one_suited": "one-suited",
    "two_suited": "two-suited",
}


# ---------------------------------------------------------------------------
# Describer
# ---------------------------------------------------------------------------

class ConventionDescriber:
    """Generates NL descriptions from concept probe statistics.

    The describer converts raw cluster statistics and probe profiles into
    sentences that a human bridge player would understand.  It also compares
    emergent conventions to known ones and annotates similarities.
    """

    def describe(
        self,
        cluster_probe_stats: dict[str, float],
        cluster_hand_stats: dict[str, float],
        auction_context: str = "",
    ) -> str:
        """Generate a natural-language description of an emergent convention.

        Args:
            cluster_probe_stats: Mean probe-predicted class per concept, e.g.
                                 ``{"hcp_range": 3.2, "spades_length": 5.1, ...}``.
            cluster_hand_stats:  Aggregate hand statistics, e.g.
                                 ``{"mean_hcp": 14.3, "std_hcp": 2.1,
                                    "balanced_frac": 0.15, "clubs_mean": 3.1, ...}``.
            auction_context:     Human-readable auction sequence, e.g.
                                 ``"1S - Pass - ?"``.

        Returns:
            A 1-3 sentence English description.
        """
        sentences: list[str] = []

        # Opening clause
        if auction_context:
            sentences.append(f"In the auction sequence {auction_context}:")
        else:
            sentences.append("This emergent convention shows the following pattern:")

        # HCP description
        mean_hcp = cluster_hand_stats.get("mean_hcp", 0.0)
        std_hcp = cluster_hand_stats.get("std_hcp", 5.0)
        hcp_phrase = self._hcp_phrase(mean_hcp, std_hcp)
        if hcp_phrase:
            sentences.append(hcp_phrase)

        # Shape description
        shape_parts: list[str] = []
        balanced_frac = cluster_hand_stats.get("balanced_frac", 0.5)
        if balanced_frac > 0.7:
            shape_parts.append("a balanced hand")
        elif balanced_frac < 0.3:
            shape_parts.append("an unbalanced hand")

        # Suit descriptions
        suit_parts: list[str] = []
        for suit in Suit:
            key = f"{_SUIT_NAMES[suit]}_mean"
            mean_len = cluster_hand_stats.get(key, 3.25)
            if mean_len >= 6.0:
                suit_parts.append(f"a long {_SUIT_NAMES[suit]} suit (avg {mean_len:.1f} cards)")
            elif mean_len >= 5.0:
                suit_parts.append(f"5+ {_SUIT_NAMES[suit]}")
            elif mean_len >= 4.0:
                suit_parts.append(f"4+ {_SUIT_NAMES[suit]}")
            elif mean_len <= 1.0:
                suit_parts.append(f"shortness in {_SUIT_NAMES[suit]}")

        if suit_parts:
            shape_parts.extend(suit_parts)

        if shape_parts:
            sentences.append("The bidder typically holds " + ", ".join(shape_parts) + ".")

        # Probe-based features
        probe_notes: list[str] = []
        if cluster_probe_stats.get("is_forcing", 0) > 0.6:
            probe_notes.append("forcing")
        if cluster_probe_stats.get("is_game_forcing", 0) > 0.6:
            probe_notes.append("game-forcing")
        if cluster_probe_stats.get("is_invitational", 0) > 0.6:
            probe_notes.append("invitational")
        if cluster_probe_stats.get("is_artificial", 0) > 0.6:
            probe_notes.append("artificial")
        if cluster_probe_stats.get("is_preemptive", 0) > 0.6:
            probe_notes.append("preemptive")
        if cluster_probe_stats.get("slam_interest", 0) > 0.6:
            probe_notes.append("slam-interested")

        if probe_notes:
            sentences.append("The bid is " + ", ".join(probe_notes) + ".")

        return " ".join(sentences)

    def compare_to_known(
        self,
        probe_profile: dict[str, float],
        known_conventions: list[Convention],
    ) -> Optional[str]:
        """Compare a probe profile to known conventions and return the closest match.

        Args:
            probe_profile:     Mean probe-predicted class per concept for the
                               emergent cluster.
            known_conventions: List of known Convention objects to compare against.

        Returns:
            A sentence like ``"This resembles Stayman (8+ HCP, asks for major)."``
            or ``None`` if no close match is found.
        """
        if not known_conventions:
            return None

        best_match: Optional[Convention] = None
        best_score = -1.0

        for conv in known_conventions:
            score = self._match_score(probe_profile, conv)
            if score > best_score:
                best_score = score
                best_match = conv

        if best_match is not None and best_score >= 0.5:
            return (
                f"This resembles the known convention '{best_match.name}': "
                f"{best_match.description}"
            )

        return None

    def describe_difference(
        self,
        emergent_stats: dict[str, float],
        known_convention: Convention,
    ) -> str:
        """Describe how an emergent convention differs from a known one.

        Args:
            emergent_stats:   Hand statistics for the emergent convention.
            known_convention: The known convention to compare against.

        Returns:
            English description of the differences.
        """
        differences: list[str] = []
        hc = known_convention.hand_constraints

        mean_hcp = emergent_stats.get("mean_hcp", 13.0)
        if mean_hcp < hc.min_hcp - 2:
            differences.append(
                f"weaker than expected (avg {mean_hcp:.0f} HCP vs "
                f"{hc.min_hcp}+ required)"
            )
        elif mean_hcp > hc.max_hcp + 2:
            differences.append(
                f"stronger than expected (avg {mean_hcp:.0f} HCP vs "
                f"{hc.max_hcp} max)"
            )

        for suit, min_len in hc.min_length.items():
            key = f"{_SUIT_NAMES[suit]}_mean"
            actual = emergent_stats.get(key, 3.25)
            if actual < min_len - 1.0:
                differences.append(
                    f"shorter {_SUIT_NAMES[suit]} (avg {actual:.1f} vs {min_len}+ expected)"
                )

        bal_frac = emergent_stats.get("balanced_frac", 0.5)
        if hc.balanced is True and bal_frac < 0.5:
            differences.append("less balanced than expected")
        elif hc.balanced is False and bal_frac > 0.5:
            differences.append("more balanced than expected")

        if not differences:
            return f"No significant differences from '{known_convention.name}'."

        return (
            f"Compared to '{known_convention.name}', this pattern is: "
            + "; ".join(differences) + "."
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _hcp_phrase(mean_hcp: float, std_hcp: float) -> str:
        """Convert HCP statistics to an English phrase."""
        low = max(0, mean_hcp - std_hcp)
        high = min(40, mean_hcp + std_hcp)

        # Find the best-matching named range
        for lo, hi, label in _HCP_RANGES:
            if lo <= mean_hcp <= hi:
                return f"The hand shows {label} ({int(low)}-{int(high)} HCP, avg {mean_hcp:.0f})."

        return f"The hand has approximately {int(low)}-{int(high)} HCP."

    @staticmethod
    def _match_score(probe_profile: dict[str, float], convention: Convention) -> float:
        """Heuristic similarity score between a probe profile and a known convention.

        Returns a score in [0, 1].
        """
        hc = convention.hand_constraints
        scores: list[float] = []

        # HCP match
        hcp_val = probe_profile.get("hcp_range", 3.0)
        # Map probe bucket (0-7) back to approximate HCP
        approx_hcp = hcp_val * 5  # rough mapping
        if hc.min_hcp <= approx_hcp <= hc.max_hcp:
            scores.append(1.0)
        else:
            dist = max(hc.min_hcp - approx_hcp, approx_hcp - hc.max_hcp, 0)
            scores.append(max(0.0, 1.0 - dist / 10.0))

        # Suit length match
        suit_probes = {
            Suit.CLUBS: "clubs_length",
            Suit.DIAMONDS: "diamonds_length",
            Suit.HEARTS: "hearts_length",
            Suit.SPADES: "spades_length",
        }
        for suit, min_len in hc.min_length.items():
            probe_key = suit_probes.get(suit)
            if probe_key and probe_key in probe_profile:
                probe_len = probe_profile[probe_key]
                if probe_len >= min_len:
                    scores.append(1.0)
                else:
                    scores.append(max(0.0, 1.0 - (min_len - probe_len) / 3.0))

        # Balance match
        if hc.balanced is not None:
            bal_probe = probe_profile.get("is_balanced", 0.5)
            if hc.balanced:
                scores.append(min(bal_probe, 1.0))
            else:
                scores.append(min(1.0 - bal_probe, 1.0))

        return float(np.mean(scores)) if scores else 0.0
