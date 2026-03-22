"""Full explanation pipeline: probes -> convention match -> NL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from bridgezero.conventions.registry import ConventionRegistry
from bridgezero.explain.probe_reader import ProbeReader, ConceptReading
from bridgezero.explain.templates import select_template, fill_template
from bridgezero.explain.confidence import ConfidenceScorer, ConfidenceTier, ConfidenceScore


# ---------------------------------------------------------------------------
# Explanation result
# ---------------------------------------------------------------------------

@dataclass
class Explanation:
    """Complete explanation of a single bid.

    Attributes:
        text:            English explanation text.
        confidence:      Confidence score (0-1).
        confidence_tier: Discrete confidence tier.
        convention_name: Name of the matched convention, or "" if natural.
        concepts:        ``{concept_name: ConceptReading}`` for all probe
                         readings used.
        template_key:    Which template was selected.
        bid_index:       The call index that was explained.
    """
    text: str
    confidence: float
    confidence_tier: ConfidenceTier
    convention_name: str = ""
    concepts: dict[str, ConceptReading] = field(default_factory=dict)
    template_key: str = ""
    bid_index: int = -1

    @property
    def is_high_confidence(self) -> bool:
        return self.confidence_tier == ConfidenceTier.HIGH

    @property
    def hedged_text(self) -> str:
        """Text with confidence-appropriate hedging."""
        prefix = self.confidence_tier.hedge_prefix
        if not prefix:
            return self.text
        return f"{prefix}{self.text}"


# ---------------------------------------------------------------------------
# Explanation generator
# ---------------------------------------------------------------------------

class ExplanationGenerator:
    """Main explanation pipeline.

    The pipeline proceeds in four stages:
    1. **Probe reading**: convert raw probe outputs into structured
       ConceptReading objects with labels and confidence.
    2. **Convention matching**: look up the bid in the ConventionRegistry
       to identify any applicable convention.
    3. **Template selection and filling**: pick the best NL template and
       fill it with probe-derived values.
    4. **Confidence scoring**: combine probe, convention, and consistency
       signals into a final confidence tier that governs hedging.
    """

    def __init__(
        self,
        registry: Optional[ConventionRegistry] = None,
        probe_reader: Optional[ProbeReader] = None,
        confidence_scorer: Optional[ConfidenceScorer] = None,
    ) -> None:
        self._registry = registry or ConventionRegistry()
        self._probe_reader = probe_reader or ProbeReader()
        self._confidence_scorer = confidence_scorer or ConfidenceScorer()

    @property
    def registry(self) -> ConventionRegistry:
        return self._registry

    @registry.setter
    def registry(self, value: ConventionRegistry) -> None:
        self._registry = value

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def explain(
        self,
        bid_index: int,
        latent_h: Optional[np.ndarray],
        probe_outputs: Optional[dict],
        auction_history: list[int],
        registry: Optional[ConventionRegistry] = None,
    ) -> Explanation:
        """Generate a complete explanation for a bid.

        Args:
            bid_index:       Call index of the bid to explain.
            latent_h:        ``(latent_dim,)`` latent vector from the
                             bidding encoder (may be None).
            probe_outputs:   Raw probe outputs ``{concept_name: logits_or_int}``.
            auction_history: Call indices before *bid_index*.
            registry:        Override registry for this call (optional).

        Returns:
            An Explanation with text, confidence, and supporting data.
        """
        reg = registry or self._registry

        # Stage 1: read probes
        concepts: dict[str, ConceptReading] = {}
        if probe_outputs:
            concepts = self._probe_reader.read(probe_outputs)

        # Stage 2: convention matching
        conv = reg.detect(auction_history, bid_index)
        conv_name = conv.name if conv else ""
        conv_confidence = 0.0

        if conv is not None:
            # Convention match confidence: higher for seeded conventions
            conv_confidence = 0.95 if conv.source == "seeded" else 0.7

        # Stage 3: template selection and filling
        # Build a dict that templates.select_template / fill_template expect
        concept_dict: dict[str, object] = dict(concepts)

        template_key = select_template(bid_index, conv_name or None, concept_dict)

        text = fill_template(
            template_key,
            concept_dict,
            bid_index,
            auction_history,
        )

        # If we have a convention explanation and it is richer, prefer it
        if conv is not None and bid_index in conv.bid_meanings:
            conv_text = conv.bid_meanings[bid_index]
            # Use convention text if the template is generic
            if template_key in ("generic_natural", "generic_unknown"):
                text = conv_text

        # Stage 4: confidence scoring
        probe_confs = [c.confidence for c in concepts.values()]
        confidence_result = self._confidence_scorer.score(
            probe_confidences=probe_confs,
            convention_match_confidence=conv_confidence,
            probe_readings=concepts,
        )

        # Apply hedging
        hedged = self._confidence_scorer.hedge_text(
            text, confidence_result.tier
        )

        return Explanation(
            text=hedged,
            confidence=confidence_result.overall,
            confidence_tier=confidence_result.tier,
            convention_name=conv_name,
            concepts=concepts,
            template_key=template_key,
            bid_index=bid_index,
        )

    # ------------------------------------------------------------------
    # Batch explanation
    # ------------------------------------------------------------------

    def explain_auction(
        self,
        auction_history: list[int],
        probe_outputs_per_bid: Optional[list[Optional[dict]]] = None,
        latents_per_bid: Optional[list[Optional[np.ndarray]]] = None,
    ) -> list[Explanation]:
        """Explain every bid in an auction sequence.

        Args:
            auction_history:      Full list of call indices.
            probe_outputs_per_bid: Probe outputs for each position (may be None).
            latents_per_bid:       Latent vectors for each position (may be None).

        Returns:
            List of Explanation objects, one per call in the auction.
        """
        explanations: list[Explanation] = []

        for i, bid_index in enumerate(auction_history):
            prefix = auction_history[:i]
            probes = None
            if probe_outputs_per_bid and i < len(probe_outputs_per_bid):
                probes = probe_outputs_per_bid[i]
            latent = None
            if latents_per_bid and i < len(latents_per_bid):
                latent = latents_per_bid[i]

            explanation = self.explain(
                bid_index=bid_index,
                latent_h=latent,
                probe_outputs=probes,
                auction_history=prefix,
            )
            explanations.append(explanation)

        return explanations

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summarise_auction(
        self,
        explanations: list[Explanation],
    ) -> str:
        """Produce a human-readable summary of an entire auction.

        Args:
            explanations: List of explanations from :meth:`explain_auction`.

        Returns:
            Multi-line summary string.
        """
        lines: list[str] = []
        seats = ["North", "East", "South", "West"]

        for i, exp in enumerate(explanations):
            seat = seats[i % 4]
            call_str = _call_name(exp.bid_index)
            conf_tag = f"[{exp.confidence_tier.value}]"
            conv_tag = f" ({exp.convention_name})" if exp.convention_name else ""
            lines.append(
                f"  {seat:5s}  {call_str:>5s}{conv_tag}  "
                f"{conf_tag}  {exp.text}"
            )

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _call_name(idx: int) -> str:
    if idx == 0:
        return "Pass"
    if idx == 1:
        return "X"
    if idx == 2:
        return "XX"
    idx -= 3
    level = idx // 5 + 1
    strains = ["C", "D", "H", "S", "NT"]
    return f"{level}{strains[idx % 5]}"
