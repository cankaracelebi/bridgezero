"""Handle opponent alert queries during play.

Combines the ProbeReader, ConventionRegistry, and ExplanationGenerator to
answer opponent questions about bid meanings in a tournament-appropriate way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from bridgezero.conventions.alert import AlertSystem, AlertInfo
from bridgezero.conventions.registry import ConventionRegistry
from bridgezero.explain.generator import ExplanationGenerator, Explanation
from bridgezero.explain.probe_reader import ProbeReader
from bridgezero.engine.types import Direction


# ---------------------------------------------------------------------------
# Query result
# ---------------------------------------------------------------------------

@dataclass
class AlertResponse:
    """Complete response to an opponent's alert query.

    Attributes:
        call_index:    The call that was queried.
        is_alert:      Whether the call is alertable.
        short_answer:  One-sentence explanation suitable for display.
        full_answer:   Detailed explanation including constraints and responses.
        convention:    Name of the relevant convention, if any.
        confidence:    Confidence in the explanation (0-1).
        explanation:   The underlying Explanation object, for programmatic use.
        alert_info:    The underlying AlertInfo, for programmatic use.
    """
    call_index: int
    is_alert: bool
    short_answer: str
    full_answer: str
    convention: str = ""
    confidence: float = 0.0
    explanation: Optional[Explanation] = None
    alert_info: Optional[AlertInfo] = None


# ---------------------------------------------------------------------------
# Alert responder
# ---------------------------------------------------------------------------

class AlertResponder:
    """Responds to opponent queries about bid meanings.

    Uses the ProbeReader + ConventionRegistry + ExplanationGenerator to
    produce both short (one-line) and full (multi-line) answers to
    opponent queries during the auction.

    In tournament bridge, the partner of the bidder must explain the
    partnership agreement (not the actual hand).  This responder simulates
    that behaviour by looking up convention agreements and augmenting them
    with concept-probe readings from the neural network.
    """

    def __init__(
        self,
        registry: Optional[ConventionRegistry] = None,
        explanation_generator: Optional[ExplanationGenerator] = None,
        alert_system: Optional[AlertSystem] = None,
        probe_reader: Optional[ProbeReader] = None,
    ) -> None:
        self._registry = registry or ConventionRegistry()
        self._generator = explanation_generator or ExplanationGenerator(
            registry=self._registry
        )
        self._alert_system = alert_system or AlertSystem(registry=self._registry)
        self._probe_reader = probe_reader or ProbeReader()

    @property
    def registry(self) -> ConventionRegistry:
        return self._registry

    @registry.setter
    def registry(self, value: ConventionRegistry) -> None:
        self._registry = value
        self._generator.registry = value
        self._alert_system.registry = value

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------

    def respond(
        self,
        call_index: int,
        auction_history: list[int],
        asking_player: Direction,
        probe_outputs: Optional[dict] = None,
        latent_h: Optional[np.ndarray] = None,
    ) -> AlertResponse:
        """Handle an opponent's query about a bid.

        Args:
            call_index:      The call being asked about.
            auction_history: Call indices before the queried call.
            asking_player:   Direction of the player asking.
            probe_outputs:   Optional probe outputs for the bidder's latent
                             state.
            latent_h:        Optional latent vector.

        Returns:
            An AlertResponse with short and full answers.
        """
        # Get alert info
        alert_info = self._alert_system.get_alert_info(
            call_index, auction_history,
            probe_preds=self._extract_preds(probe_outputs),
        )

        # Get full explanation
        explanation = self._generator.explain(
            bid_index=call_index,
            latent_h=latent_h,
            probe_outputs=probe_outputs,
            auction_history=auction_history,
        )

        # Build short answer (one sentence)
        short_answer = self._build_short_answer(
            call_index, alert_info, explanation
        )

        # Build full answer (for "tell me more" queries)
        full_answer = self._build_full_answer(
            call_index, auction_history, alert_info, explanation, asking_player
        )

        return AlertResponse(
            call_index=call_index,
            is_alert=alert_info.should_alert,
            short_answer=short_answer,
            full_answer=full_answer,
            convention=alert_info.convention_name,
            confidence=explanation.confidence,
            explanation=explanation,
            alert_info=alert_info,
        )

    def check_alerts(
        self,
        auction_history: list[int],
        probe_outputs_per_bid: Optional[list[Optional[dict]]] = None,
    ) -> list[AlertInfo]:
        """Check which bids in an auction should be alerted.

        Args:
            auction_history:       Full list of call indices.
            probe_outputs_per_bid: Optional probe outputs per bid position.

        Returns:
            List of AlertInfo for bids that should be alerted.
        """
        alerts: list[AlertInfo] = []

        for i, call_index in enumerate(auction_history):
            prefix = auction_history[:i]
            probe_preds = None
            if probe_outputs_per_bid and i < len(probe_outputs_per_bid):
                raw = probe_outputs_per_bid[i]
                if raw is not None:
                    probe_preds = self._extract_preds(raw)

            info = self._alert_system.get_alert_info(
                call_index, prefix, probe_preds
            )
            if info.should_alert:
                alerts.append(info)

        return alerts

    def explain_auction(
        self,
        auction_history: list[int],
        probe_outputs_per_bid: Optional[list[Optional[dict]]] = None,
        latents_per_bid: Optional[list[Optional[np.ndarray]]] = None,
    ) -> list[AlertResponse]:
        """Explain every bid in an auction, producing AlertResponses.

        Args:
            auction_history:       Full list of call indices.
            probe_outputs_per_bid: Optional probe outputs per position.
            latents_per_bid:       Optional latent vectors per position.

        Returns:
            One AlertResponse per bid.
        """
        responses: list[AlertResponse] = []
        seats = [Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST]

        for i, call_index in enumerate(auction_history):
            prefix = auction_history[:i]
            probes = None
            if probe_outputs_per_bid and i < len(probe_outputs_per_bid):
                probes = probe_outputs_per_bid[i]
            latent = None
            if latents_per_bid and i < len(latents_per_bid):
                latent = latents_per_bid[i]

            # The "asking player" is the next opponent
            bidder = seats[i % 4]
            asking = bidder.lho

            resp = self.respond(
                call_index=call_index,
                auction_history=prefix,
                asking_player=asking,
                probe_outputs=probes,
                latent_h=latent,
            )
            responses.append(resp)

        return responses

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_preds(
        self, probe_outputs: Optional[dict]
    ) -> Optional[dict[str, int]]:
        """Convert probe outputs to integer predictions."""
        if probe_outputs is None:
            return None

        readings = self._probe_reader.read(probe_outputs)
        return {name: reading.value for name, reading in readings.items()}

    def _build_short_answer(
        self,
        call_index: int,
        alert_info: AlertInfo,
        explanation: Explanation,
    ) -> str:
        """Build a concise one-sentence answer."""
        call_str = _call_name(call_index)

        if alert_info.should_alert:
            prefix = "Alert! "
        else:
            prefix = ""

        if alert_info.convention_name:
            conv = self._registry.get(alert_info.convention_name)
            if conv and call_index in conv.bid_meanings:
                return f"{prefix}{conv.bid_meanings[call_index]}"

        # Fall back to explanation text
        return f"{prefix}{explanation.text}"

    def _build_full_answer(
        self,
        call_index: int,
        auction_history: list[int],
        alert_info: AlertInfo,
        explanation: Explanation,
        asking_player: Direction,
    ) -> str:
        """Build a detailed multi-line answer."""
        call_str = _call_name(call_index)
        lines: list[str] = []

        # Header
        alert_tag = " [ALERT]" if alert_info.should_alert else ""
        lines.append(f"Query about {call_str}{alert_tag}:")
        lines.append("")

        # Convention info
        if alert_info.convention_name:
            conv = self._registry.get(alert_info.convention_name)
            if conv:
                lines.append(f"Convention: {conv.name}")
                lines.append(f"  {conv.description}")
                lines.append(f"  Requirements: {conv.hand_constraints.describe()}")

                if call_index in conv.bid_meanings:
                    lines.append(f"  Meaning: {conv.bid_meanings[call_index]}")

                if conv.responses:
                    lines.append("  Expected responses:")
                    for ridx, rmean in sorted(conv.responses.items()):
                        lines.append(f"    {_call_name(ridx)}: {rmean}")
                lines.append("")

        # Explanation
        lines.append(f"Explanation ({explanation.confidence_tier.value} confidence):")
        lines.append(f"  {explanation.text}")
        lines.append("")

        # Probe summary
        if explanation.concepts:
            lines.append("Probe readings:")
            summary = self._probe_reader.summarise(explanation.concepts)
            lines.append(summary)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _call_name(idx: int) -> str:
    if idx == 0:
        return "Pass"
    if idx == 1:
        return "Double"
    if idx == 2:
        return "Redouble"
    idx -= 3
    level = idx // 5 + 1
    strains = ["C", "D", "H", "S", "NT"]
    return f"{level}{strains[idx % 5]}"
