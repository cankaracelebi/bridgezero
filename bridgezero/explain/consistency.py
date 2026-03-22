"""Post-deal consistency checking: did explanations match actual hands?

After the play is complete and all hands are revealed, this module checks
whether the explanations given during the auction were accurate.  This
provides a ground-truth feedback signal for improving the explanation system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from bridgezero.conventions.convention import HandConstraints
from bridgezero.conventions.registry import ConventionRegistry
from bridgezero.engine.types import Hand, Suit
from bridgezero.explain.generator import Explanation
from bridgezero.explain.probe_reader import ConceptReading
from bridgezero.bidding.concepts import extract_all_hand_concepts


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class ConsistencyIssue:
    """A single inconsistency between explanation and actual hand.

    Attributes:
        concept:   The concept that was inconsistent.
        claimed:   What the explanation said / implied.
        actual:    What the hand actually showed.
        severity:  ``"minor"`` (off by 1 bucket), ``"major"`` (off by 2+),
                   or ``"critical"`` (factually wrong).
    """
    concept: str
    claimed: str
    actual: str
    severity: str = "minor"


@dataclass
class ConsistencyResult:
    """Result of checking one explanation against the actual hand.

    Attributes:
        consistent:      True if no major or critical issues were found.
        score:           Consistency score in [0, 1].
        issues:          List of specific inconsistencies.
        n_concepts_checked: How many concepts were compared.
        explanation_text: The original explanation text.
    """
    consistent: bool
    score: float
    issues: list[ConsistencyIssue] = field(default_factory=list)
    n_concepts_checked: int = 0
    explanation_text: str = ""


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------

class ConsistencyChecker:
    """After hands are revealed, check if explanations were accurate.

    The checker compares each concept mentioned or implied by an Explanation
    against the ground-truth concept values extracted from the actual hand.
    It produces a consistency score and a list of specific issues.
    """

    def __init__(
        self,
        registry: Optional[ConventionRegistry] = None,
        minor_tolerance: int = 1,
    ) -> None:
        self._registry = registry or ConventionRegistry()
        self.minor_tolerance = minor_tolerance  # bucket diff tolerated as "minor"

    # ------------------------------------------------------------------
    # Single check
    # ------------------------------------------------------------------

    def check(
        self,
        explanation: Explanation,
        actual_hand: Hand,
    ) -> ConsistencyResult:
        """Check whether an explanation is consistent with the actual hand.

        Args:
            explanation: The Explanation produced during the auction.
            actual_hand: The actual hand of the bidder, revealed post-play.

        Returns:
            A ConsistencyResult with score, consistency flag, and issues.
        """
        issues: list[ConsistencyIssue] = []

        # Extract ground-truth concepts from the actual hand
        actual_concepts = extract_all_hand_concepts(actual_hand)

        # Compare explanation's probe readings against ground truth
        n_checked = 0
        n_correct = 0

        for concept_name, reading in explanation.concepts.items():
            if concept_name not in actual_concepts:
                continue  # bid-meaning concepts can't be checked against hand

            actual_val = actual_concepts[concept_name]
            predicted_val = reading.value if isinstance(reading, ConceptReading) else int(reading)

            n_checked += 1
            diff = abs(predicted_val - actual_val)

            if diff == 0:
                n_correct += 1
            elif diff <= self.minor_tolerance:
                n_correct += 0.5  # partial credit
                issues.append(ConsistencyIssue(
                    concept=concept_name,
                    claimed=self._describe_value(concept_name, predicted_val),
                    actual=self._describe_value(concept_name, actual_val),
                    severity="minor",
                ))
            else:
                severity = "critical" if diff >= 3 else "major"
                issues.append(ConsistencyIssue(
                    concept=concept_name,
                    claimed=self._describe_value(concept_name, predicted_val),
                    actual=self._describe_value(concept_name, actual_val),
                    severity=severity,
                ))

        # Check convention constraints
        conv_issues = self._check_convention_constraints(
            explanation, actual_hand
        )
        issues.extend(conv_issues)

        # Compute score
        if n_checked > 0:
            base_score = n_correct / n_checked
        else:
            base_score = 1.0  # no checkable concepts -> assume OK

        # Penalise for convention constraint violations
        n_critical = sum(1 for i in issues if i.severity == "critical")
        n_major = sum(1 for i in issues if i.severity == "major")
        penalty = 0.15 * n_critical + 0.05 * n_major
        score = max(0.0, min(1.0, base_score - penalty))

        consistent = n_critical == 0 and n_major == 0

        return ConsistencyResult(
            consistent=consistent,
            score=score,
            issues=issues,
            n_concepts_checked=n_checked,
            explanation_text=explanation.text,
        )

    # ------------------------------------------------------------------
    # Batch check
    # ------------------------------------------------------------------

    def check_auction(
        self,
        explanations: list[Explanation],
        actual_hands: list[Hand],
        dealer_index: int = 0,
    ) -> list[ConsistencyResult]:
        """Check all explanations in an auction against actual hands.

        Args:
            explanations:  List of Explanation objects, one per bid.
            actual_hands:  The four hands ``[N, E, S, W]``.
            dealer_index:  Index into actual_hands for the dealer (default 0
                           for North).

        Returns:
            List of ConsistencyResult, one per explanation.
        """
        results: list[ConsistencyResult] = []

        for i, exp in enumerate(explanations):
            hand_idx = (dealer_index + i) % 4
            hand = actual_hands[hand_idx]
            result = self.check(exp, hand)
            results.append(result)

        return results

    def aggregate(
        self,
        results: list[ConsistencyResult],
    ) -> dict[str, float]:
        """Aggregate consistency results across an auction or multiple deals.

        Args:
            results: List of ConsistencyResult objects.

        Returns:
            Summary statistics: ``{"mean_score", "consistent_frac",
            "n_critical", "n_major", "n_minor"}``.
        """
        if not results:
            return {
                "mean_score": 1.0,
                "consistent_frac": 1.0,
                "n_critical": 0,
                "n_major": 0,
                "n_minor": 0,
            }

        scores = [r.score for r in results]
        consistent_count = sum(1 for r in results if r.consistent)
        all_issues = [issue for r in results for issue in r.issues]

        return {
            "mean_score": sum(scores) / len(scores),
            "consistent_frac": consistent_count / len(results),
            "n_critical": sum(1 for i in all_issues if i.severity == "critical"),
            "n_major": sum(1 for i in all_issues if i.severity == "major"),
            "n_minor": sum(1 for i in all_issues if i.severity == "minor"),
        }

    def report(
        self,
        results: list[ConsistencyResult],
    ) -> str:
        """Generate a human-readable consistency report.

        Args:
            results: List of ConsistencyResult objects.

        Returns:
            Multi-line report string.
        """
        agg = self.aggregate(results)
        lines: list[str] = []
        lines.append("Explanation Consistency Report")
        lines.append("=" * 40)
        lines.append(f"  Bids checked:      {len(results)}")
        lines.append(f"  Mean score:        {agg['mean_score']:.3f}")
        lines.append(f"  Consistent:        {agg['consistent_frac']:.1%}")
        lines.append(f"  Critical issues:   {agg['n_critical']}")
        lines.append(f"  Major issues:      {agg['n_major']}")
        lines.append(f"  Minor issues:      {agg['n_minor']}")
        lines.append("")

        for i, result in enumerate(results):
            if result.issues:
                lines.append(f"  Bid {i}: score={result.score:.3f}")
                for issue in result.issues:
                    lines.append(
                        f"    [{issue.severity}] {issue.concept}: "
                        f"claimed {issue.claimed}, actual {issue.actual}"
                    )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_convention_constraints(
        self,
        explanation: Explanation,
        actual_hand: Hand,
    ) -> list[ConsistencyIssue]:
        """Check if the hand satisfies the matched convention's constraints."""
        issues: list[ConsistencyIssue] = []

        if not explanation.convention_name:
            return issues

        conv = self._registry.get(explanation.convention_name)
        if conv is None:
            return issues

        hc = conv.hand_constraints
        hcp = actual_hand.hcp()

        if hcp < hc.min_hcp:
            issues.append(ConsistencyIssue(
                concept="convention_hcp_min",
                claimed=f"{hc.min_hcp}+ HCP",
                actual=f"{hcp} HCP",
                severity="major" if hcp < hc.min_hcp - 3 else "minor",
            ))

        if hcp > hc.max_hcp:
            issues.append(ConsistencyIssue(
                concept="convention_hcp_max",
                claimed=f"{hc.max_hcp} max HCP",
                actual=f"{hcp} HCP",
                severity="major" if hcp > hc.max_hcp + 3 else "minor",
            ))

        for suit, min_len in hc.min_length.items():
            actual_len = actual_hand.suit_length(suit)
            if actual_len < min_len:
                issues.append(ConsistencyIssue(
                    concept=f"convention_{suit.name.lower()}_length",
                    claimed=f"{min_len}+ {suit.symbol}",
                    actual=f"{actual_len} {suit.symbol}",
                    severity="major" if actual_len < min_len - 1 else "minor",
                ))

        if hc.balanced is True and not actual_hand.is_balanced():
            issues.append(ConsistencyIssue(
                concept="convention_balanced",
                claimed="balanced",
                actual=f"unbalanced ({actual_hand.distribution()})",
                severity="major",
            ))
        elif hc.balanced is False and actual_hand.is_balanced():
            issues.append(ConsistencyIssue(
                concept="convention_balanced",
                claimed="unbalanced",
                actual="balanced",
                severity="minor",
            ))

        return issues

    @staticmethod
    def _describe_value(concept_name: str, value: int) -> str:
        """Produce a human-readable description of a concept value."""
        if concept_name == "hcp_range":
            labels = ["0-3", "4-7", "8-10", "11-12", "13-15", "16-17", "18-19", "20+"]
            return labels[value] if value < len(labels) else str(value)

        if concept_name.endswith("_length"):
            return f"{value}+" if value >= 7 else str(value)

        if concept_name.endswith("_quality"):
            labels = ["poor", "fair", "good"]
            return labels[value] if value < len(labels) else str(value)

        if concept_name.endswith("_honor_texture"):
            labels = ["scattered", "tenace", "solid"]
            return labels[value] if value < len(labels) else str(value)

        if concept_name in ("is_balanced", "is_semi_balanced", "is_one_suited",
                             "is_two_suited", "has_void", "has_singleton"):
            return "yes" if value else "no"

        if concept_name in ("ace_count", "king_count"):
            return str(value)

        if concept_name == "longest_suit":
            suits = ["clubs", "diamonds", "hearts", "spades"]
            return suits[value] if value < len(suits) else str(value)

        return str(value)
