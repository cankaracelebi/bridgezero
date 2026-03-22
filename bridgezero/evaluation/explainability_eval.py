"""Explanation quality metrics.

Measures how well the agent's internal representations support
human-understandable explanations, across multiple dimensions:

  - Probe accuracy: do probes correctly read hand features from the latent?
  - Explanation consistency: do NL explanations match the actual hand?
  - Causal scores: does perturbing the probe direction change the policy?
  - Confidence calibration: are confidence scores well-calibrated?
  - Coverage: what fraction of bids have high-confidence explanations?
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Sequence, Callable

import numpy as np

from bridgezero.engine.types import (
    Deal,
    Direction,
    Hand,
    Vulnerability,
)
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GamePhase
from bridgezero.engine.auction import Auction
from bridgezero.agents.base import Agent
from bridgezero.bidding.concepts import (
    CONCEPT_DEFS,
    ConceptDef,
    extract_all_hand_concepts,
    hand_concept_indices,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class ProbeAccuracyResult:
    """Per-probe accuracy on a test set."""
    per_probe: dict[str, float] = field(default_factory=dict)

    @property
    def mean_accuracy(self) -> float:
        if not self.per_probe:
            return 0.0
        return sum(self.per_probe.values()) / len(self.per_probe)

    def summary(self) -> str:
        lines = [
            f"Probe Accuracy (mean = {self.mean_accuracy:.1%}):",
        ]
        for name, acc in sorted(self.per_probe.items(), key=lambda x: -x[1]):
            lines.append(f"  {name:<30} {acc:.1%}")
        return "\n".join(lines)


@dataclass
class CausalScoreResult:
    """Per-probe causal relevance score."""
    per_probe: dict[str, float] = field(default_factory=dict)

    @property
    def mean_score(self) -> float:
        if not self.per_probe:
            return 0.0
        return sum(self.per_probe.values()) / len(self.per_probe)

    @property
    def fraction_causal(self) -> float:
        """Fraction of probes with causal score > 0.1."""
        if not self.per_probe:
            return 0.0
        causal = sum(1 for v in self.per_probe.values() if v > 0.1)
        return causal / len(self.per_probe)

    def summary(self) -> str:
        lines = [
            f"Causal Scores (mean = {self.mean_score:.3f}, "
            f"causal fraction = {self.fraction_causal:.1%}):",
        ]
        for name, score in sorted(self.per_probe.items(), key=lambda x: -x[1]):
            marker = "*" if score > 0.1 else " "
            lines.append(f"  {marker} {name:<30} {score:.3f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ExplainabilityEvaluator
# ---------------------------------------------------------------------------

class ExplainabilityEvaluator:
    """Measures explanation quality across multiple dimensions.

    This evaluator works with any agent.  For probes and causal scores,
    it requires callables that extract probe predictions and latent
    representations from the agent's forward pass.  If these are not
    provided, those evaluations are skipped.

    Args:
        seed: Random seed for deal generation.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    # -----------------------------------------------------------------
    # Probe accuracy
    # -----------------------------------------------------------------

    def probe_accuracy(
        self,
        probe_predict_fn: Callable[[Hand], dict[str, int]],
        test_hands: Sequence[Hand],
    ) -> ProbeAccuracyResult:
        """Evaluate probe prediction accuracy on a set of test hands.

        Args:
            probe_predict_fn: Function that takes a Hand and returns a dict
                mapping concept name -> predicted class label.
            test_hands: Hands to evaluate on.

        Returns:
            ProbeAccuracyResult with per-probe accuracy.
        """
        correct: dict[str, int] = {}
        total: dict[str, int] = {}

        for hand in test_hands:
            # Ground truth from concept extractors
            gt = extract_all_hand_concepts(hand)
            # Predictions from probes
            try:
                pred = probe_predict_fn(hand)
            except Exception:
                logger.debug("Probe prediction failed for a hand, skipping.")
                continue

            for name, gt_label in gt.items():
                total[name] = total.get(name, 0) + 1
                if name in pred and pred[name] == gt_label:
                    correct[name] = correct.get(name, 0) + 1

        result = ProbeAccuracyResult()
        for name in total:
            result.per_probe[name] = correct.get(name, 0) / total[name]
        return result

    # -----------------------------------------------------------------
    # Explanation consistency
    # -----------------------------------------------------------------

    def explanation_consistency(
        self,
        agent: Agent,
        explain_fn: Callable[[Deal, Direction, Auction], dict[str, int]] | None,
        num_deals: int = 500,
    ) -> float:
        """Measure how often explanations match the actual hand.

        For each bidding decision, the ``explain_fn`` is called to get
        concept predictions from the agent's current state.  These are
        compared against the ground truth extracted directly from the hand.

        Args:
            agent: Agent to evaluate.
            explain_fn: Function (deal, perspective, auction) -> concept preds.
                If None, returns 0.0.
            num_deals: Number of random deals.

        Returns:
            Float in [0, 1]: fraction of concept predictions that match.
        """
        if explain_fn is None:
            return 0.0

        total_checks = 0
        matching_checks = 0

        for i in range(num_deals):
            deal = deal_random(
                dealer=Direction(i % 4),
                vulnerability=Vulnerability(i % 4),
                rng=self.rng,
            )
            agent.reset()
            game = Game(deal)

            while game.phase == GamePhase.BIDDING:
                player = game.current_player
                hand = deal.hands[player]
                auction = game.auction

                # Get agent's explanation
                try:
                    preds = explain_fn(deal, player, auction)
                except Exception:
                    preds = {}

                # Ground truth
                gt = extract_all_hand_concepts(hand)

                for name, gt_label in gt.items():
                    if name in preds:
                        total_checks += 1
                        if preds[name] == gt_label:
                            matching_checks += 1

                # Actually make the bid
                bid = agent.select_bid(
                    hand_idx=player.value,
                    auction=auction,
                    deal=deal,
                )
                game.make_call(bid)

        return matching_checks / max(total_checks, 1)

    # -----------------------------------------------------------------
    # Causal probe scores
    # -----------------------------------------------------------------

    def causal_scores(
        self,
        get_latent_fn: Callable[[Hand, Auction, Direction], np.ndarray],
        get_policy_fn: Callable[[np.ndarray], np.ndarray],
        probe_weights: dict[str, np.ndarray],
        test_hands: Sequence[tuple[Hand, Auction, Direction]],
        perturbation_scale: float = 2.0,
    ) -> CausalScoreResult:
        """Compute causal relevance of each probe.

        For each probe, perturb the latent representation along the
        probe's weight direction and measure the resulting KL divergence
        of the policy output.  Higher KL means the probe direction is
        more causally relevant to the agent's decisions.

        Args:
            get_latent_fn: (hand, auction, perspective) -> latent vector.
            get_policy_fn: latent -> policy distribution (softmax probs).
            probe_weights: dict mapping probe name -> weight vector.
            test_hands: Test samples as (hand, auction, perspective) tuples.
            perturbation_scale: How far to perturb along the probe direction.

        Returns:
            CausalScoreResult with per-probe causal scores.
        """
        result = CausalScoreResult()

        for probe_name, w in probe_weights.items():
            kl_values: list[float] = []
            w_norm = w / (np.linalg.norm(w) + 1e-8)

            for hand, auction, perspective in test_hands:
                try:
                    h = get_latent_fn(hand, auction, perspective)
                    p_orig = get_policy_fn(h)

                    # Perturb along probe direction
                    h_pert = h + perturbation_scale * w_norm
                    p_pert = get_policy_fn(h_pert)

                    # KL divergence (orig || perturbed)
                    kl = self._kl_divergence(p_orig, p_pert)
                    kl_values.append(kl)
                except Exception:
                    continue

            if kl_values:
                result.per_probe[probe_name] = float(np.mean(kl_values))
            else:
                result.per_probe[probe_name] = 0.0

        return result

    # -----------------------------------------------------------------
    # Confidence calibration
    # -----------------------------------------------------------------

    def confidence_calibration(
        self,
        confidence_fn: Callable[[Hand, Auction, Direction], float],
        test_data: Sequence[tuple[Hand, Auction, Direction, bool]],
        num_bins: int = 10,
    ) -> float:
        """Measure calibration of confidence scores.

        Each entry in ``test_data``:
          (hand, auction, perspective, is_correct_bool)

        Groups predictions into bins by confidence and measures the
        expected calibration error (ECE): the mean absolute difference
        between predicted confidence and actual accuracy per bin.

        Args:
            confidence_fn: (hand, auction, perspective) -> confidence [0,1].
            test_data: Test samples with correctness labels.
            num_bins: Number of calibration bins.

        Returns:
            Expected calibration error (lower is better).
        """
        bin_correct: dict[int, list[bool]] = {i: [] for i in range(num_bins)}
        bin_confidences: dict[int, list[float]] = {i: [] for i in range(num_bins)}

        for hand, auction, perspective, is_correct in test_data:
            try:
                conf = confidence_fn(hand, auction, perspective)
            except Exception:
                continue

            conf = max(0.0, min(1.0, conf))
            bin_idx = min(int(conf * num_bins), num_bins - 1)
            bin_correct[bin_idx].append(is_correct)
            bin_confidences[bin_idx].append(conf)

        ece = 0.0
        total_samples = sum(len(v) for v in bin_correct.values())
        if total_samples == 0:
            return 1.0

        for i in range(num_bins):
            n = len(bin_correct[i])
            if n == 0:
                continue
            avg_confidence = sum(bin_confidences[i]) / n
            avg_accuracy = sum(bin_correct[i]) / n
            ece += (n / total_samples) * abs(avg_accuracy - avg_confidence)

        return ece

    # -----------------------------------------------------------------
    # Coverage rate
    # -----------------------------------------------------------------

    def coverage_rate(
        self,
        agent: Agent,
        confidence_fn: Callable[[Deal, Direction, Auction], float] | None,
        num_deals: int = 500,
        threshold: float = 0.7,
    ) -> float:
        """Fraction of bids with high-confidence explanations.

        Args:
            agent: Agent to evaluate.
            confidence_fn: (deal, perspective, auction) -> confidence [0,1].
                If None, returns 0.0.
            num_deals: Number of random deals.
            threshold: Confidence threshold for "high confidence".

        Returns:
            Float in [0, 1]: fraction of bids above the threshold.
        """
        if confidence_fn is None:
            return 0.0

        total_bids = 0
        covered_bids = 0

        for i in range(num_deals):
            deal = deal_random(
                dealer=Direction(i % 4),
                vulnerability=Vulnerability(i % 4),
                rng=self.rng,
            )
            agent.reset()
            game = Game(deal)

            while game.phase == GamePhase.BIDDING:
                player = game.current_player
                auction = game.auction

                bid = agent.select_bid(
                    hand_idx=player.value,
                    auction=auction,
                    deal=deal,
                )

                if bid.is_bid:
                    total_bids += 1
                    try:
                        conf = confidence_fn(deal, player, auction)
                        if conf >= threshold:
                            covered_bids += 1
                    except Exception:
                        pass

                game.make_call(bid)

        return covered_bids / max(total_bids, 1)

    # -----------------------------------------------------------------
    # Full report
    # -----------------------------------------------------------------

    def summary(
        self,
        probe_result: ProbeAccuracyResult | None = None,
        consistency: float | None = None,
        causal_result: CausalScoreResult | None = None,
        calibration_ece: float | None = None,
        coverage: float | None = None,
    ) -> str:
        """Format all results into a readable report."""
        lines = ["=" * 60, "  Explainability Evaluation Report", "=" * 60]

        if probe_result is not None:
            lines.append(f"\n  Mean probe accuracy: {probe_result.mean_accuracy:.1%}")
            lines.append(f"  ({len(probe_result.per_probe)} probes evaluated)")

        if consistency is not None:
            lines.append(f"\n  Explanation consistency: {consistency:.1%}")

        if causal_result is not None:
            lines.append(f"\n  Mean causal score: {causal_result.mean_score:.3f}")
            lines.append(f"  Fraction causally relevant: {causal_result.fraction_causal:.1%}")

        if calibration_ece is not None:
            lines.append(f"\n  Confidence calibration (ECE): {calibration_ece:.3f}")

        if coverage is not None:
            lines.append(f"\n  Explanation coverage: {coverage:.1%}")

        lines.append("=" * 60)
        return "\n".join(lines)

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """KL(p || q) for discrete distributions, with clipping."""
        p = np.clip(p, 1e-10, 1.0)
        q = np.clip(q, 1e-10, 1.0)
        return float(np.sum(p * np.log(p / q)))
