"""Alert system: opponents can query bid meanings during the auction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from bridgezero.conventions.convention import Convention
from bridgezero.conventions.registry import ConventionRegistry
from bridgezero.engine.types import Call, CallType, Direction, Strain


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class AlertInfo:
    """Information produced by the alert system for a single call.

    Attributes:
        call_index:      The call that was (or should be) alerted.
        should_alert:    Whether the call requires an alert.
        convention_name: Name of the applicable convention, if any.
        explanation:     Natural-language explanation for opponents.
        confidence:      Confidence in the explanation (0-1).
        artificial:      Whether the bid is artificial (not showing the
                         named suit).
    """
    call_index: int
    should_alert: bool
    convention_name: str = ""
    explanation: str = ""
    confidence: float = 1.0
    artificial: bool = False


# ---------------------------------------------------------------------------
# Alert rules
# ---------------------------------------------------------------------------

# Bids that are ALWAYS alertable regardless of convention
_ALWAYS_ALERT_NAMES = frozenset({
    "stayman",
    "jacoby_transfer_hearts",
    "jacoby_transfer_spades",
    "gerber",
    "strong_2c",
    "new_minor_forcing",
    "fourth_suit_forcing",
})

# Bids that are NEVER alertable (natural, universally understood)
_NEVER_ALERT_INDICES = frozenset({0})  # Pass is never alerted


def _call_name(idx: int) -> str:
    """Convert a call index to a readable string."""
    if idx == 0:
        return "Pass"
    if idx == 1:
        return "Double"
    if idx == 2:
        return "Redouble"
    idx -= 3
    level = idx // 5 + 1
    strains = ["C", "D", "H", "S", "NT"]
    strain = strains[idx % 5]
    return f"{level}{strain}"


# ---------------------------------------------------------------------------
# Alert system
# ---------------------------------------------------------------------------

class AlertSystem:
    """Handles opponent queries about bid meanings.

    In competitive bridge, certain bids must be "alerted" to inform the
    opponents that the bid has a special (often artificial) meaning.
    Opponents may then ask for an explanation.

    This system:
    1. Determines whether a call should be alerted.
    2. Generates explanations combining convention-registry lookups with
       concept-probe predictions.
    3. Responds to opponent queries with appropriately detailed answers.
    """

    def __init__(self, registry: Optional[ConventionRegistry] = None) -> None:
        self._registry = registry or ConventionRegistry()

    @property
    def registry(self) -> ConventionRegistry:
        return self._registry

    @registry.setter
    def registry(self, value: ConventionRegistry) -> None:
        self._registry = value

    # ------------------------------------------------------------------
    # Should alert?
    # ------------------------------------------------------------------

    def should_alert(
        self,
        call_index: int,
        auction_history: list[int],
    ) -> bool:
        """Determine whether *call_index* must be alerted.

        Args:
            call_index:      The call that was just made.
            auction_history: Call indices before *call_index*.

        Returns:
            True if the call should be alerted.
        """
        if call_index in _NEVER_ALERT_INDICES:
            return False

        conv = self._registry.detect(auction_history, call_index)
        if conv is None:
            return False

        # Named conventions that are always alertable
        if conv.name in _ALWAYS_ALERT_NAMES:
            return True

        return conv.alertable

    # ------------------------------------------------------------------
    # Explanation for opponents
    # ------------------------------------------------------------------

    def explain_to_opponent(
        self,
        call_index: int,
        auction_history: list[int],
        probe_preds: Optional[dict[str, int]] = None,
    ) -> str:
        """Generate an explanation of *call_index* suitable for an opponent.

        The explanation is built from three sources (in priority order):
        1. The convention registry's stored bid meaning.
        2. Concept-probe predictions (if available).
        3. A generic description based on the call itself.

        Args:
            call_index:      The call to explain.
            auction_history: Auction history before the call.
            probe_preds:     (Optional) concept probe predictions for the
                             bidder's latent state.

        Returns:
            Natural-language explanation string.
        """
        call_str = _call_name(call_index)
        conv = self._registry.detect(auction_history, call_index)

        # Build explanation from convention
        if conv is not None:
            meaning = conv.explain(call_index)
            parts = [meaning]

            # Augment with probe info if available
            if probe_preds is not None:
                probe_notes = self._probe_notes(probe_preds)
                if probe_notes:
                    parts.append(f"Probes suggest: {probe_notes}")

            if conv.alertable:
                parts.append("(Alert)")

            return " ".join(parts)

        # No convention match: try probe-based explanation
        if probe_preds is not None:
            probe_desc = self._probe_description(call_index, probe_preds)
            if probe_desc:
                return probe_desc

        # Fallback: generic description
        return self._generic_explanation(call_index)

    # ------------------------------------------------------------------
    # Opponent query
    # ------------------------------------------------------------------

    def query(
        self,
        call_index: int,
        auction_history: list[int],
        asking_player: Direction,
        probe_preds: Optional[dict[str, int]] = None,
    ) -> str:
        """Handle a formal query from an opponent about a bid.

        In tournament bridge, opponents have the right to ask about the
        meaning of any call.  The answer should describe the partnership
        agreement, not the actual hand.

        Args:
            call_index:      The call being queried.
            auction_history: Auction before the call.
            asking_player:   The Direction of the player asking.
            probe_preds:     Optional probe predictions.

        Returns:
            A formal answer string.
        """
        call_str = _call_name(call_index)
        conv = self._registry.detect(auction_history, call_index)

        header = f"Regarding {call_str}:"

        if conv is not None:
            meaning = conv.explain(call_index)
            constraints = conv.hand_constraints.describe()
            alert_note = " This bid is alertable." if conv.alertable else ""

            response_text = ""
            if conv.responses:
                resp_lines: list[str] = []
                for ridx, rmean in sorted(conv.responses.items()):
                    resp_lines.append(f"  {_call_name(ridx)}: {rmean}")
                response_text = "\nExpected responses:\n" + "\n".join(resp_lines)

            return (
                f"{header} {meaning}\n"
                f"Partnership agreement: {conv.description}\n"
                f"Typical hand: {constraints}{alert_note}"
                f"{response_text}"
            )

        # No convention: use probes or generic
        explanation = self.explain_to_opponent(
            call_index, auction_history, probe_preds
        )
        return f"{header} {explanation}\nNo specific convention agreement applies."

    # ------------------------------------------------------------------
    # Full alert info
    # ------------------------------------------------------------------

    def get_alert_info(
        self,
        call_index: int,
        auction_history: list[int],
        probe_preds: Optional[dict[str, int]] = None,
    ) -> AlertInfo:
        """Build a complete AlertInfo for a call.

        Args:
            call_index:      The call to analyze.
            auction_history: Auction before the call.
            probe_preds:     Optional probe predictions.

        Returns:
            AlertInfo with all relevant fields populated.
        """
        alert = self.should_alert(call_index, auction_history)
        conv = self._registry.detect(auction_history, call_index)
        explanation = self.explain_to_opponent(
            call_index, auction_history, probe_preds
        )

        conv_name = conv.name if conv else ""
        artificial = False
        confidence = 0.5

        if conv is not None:
            confidence = 0.9
            # A bid is artificial if it doesn't promise the named suit
            artificial = conv.alertable and any(
                kw in conv.name
                for kw in ("stayman", "transfer", "gerber", "strong_2c",
                            "blackwood", "forcing", "splinter")
            )
        elif probe_preds is not None:
            confidence = 0.6

        return AlertInfo(
            call_index=call_index,
            should_alert=alert,
            convention_name=conv_name,
            explanation=explanation,
            confidence=confidence,
            artificial=artificial,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _probe_notes(probe_preds: dict[str, int]) -> str:
        """Extract key observations from probe predictions."""
        notes: list[str] = []

        # HCP range
        hcp_bucket = probe_preds.get("hcp_range", -1)
        hcp_labels = ["0-3", "4-7", "8-10", "11-12", "13-15", "16-17", "18-19", "20+"]
        if 0 <= hcp_bucket < len(hcp_labels):
            notes.append(f"{hcp_labels[hcp_bucket]} HCP")

        # Suit lengths
        for suit_name in ("spades", "hearts", "diamonds", "clubs"):
            length = probe_preds.get(f"{suit_name}_length", -1)
            if length >= 5:
                notes.append(f"{length}+ {suit_name}")

        # Shape
        if probe_preds.get("is_balanced", 0) == 1:
            notes.append("balanced")
        if probe_preds.get("has_void", 0) == 1:
            notes.append("void")
        if probe_preds.get("has_singleton", 0) == 1:
            notes.append("singleton")

        return ", ".join(notes)

    @staticmethod
    def _probe_description(call_index: int, probe_preds: dict[str, int]) -> str:
        """Build a description from probes when no convention matches."""
        call_str = _call_name(call_index)
        parts: list[str] = [f"{call_str}: natural bid."]

        hcp_bucket = probe_preds.get("hcp_range", -1)
        hcp_labels = ["0-3", "4-7", "8-10", "11-12", "13-15", "16-17", "18-19", "20+"]
        if 0 <= hcp_bucket < len(hcp_labels):
            parts.append(f"Approximately {hcp_labels[hcp_bucket]} HCP.")

        long_suits: list[str] = []
        for suit_name in ("spades", "hearts", "diamonds", "clubs"):
            length = probe_preds.get(f"{suit_name}_length", 0)
            if length >= 4:
                long_suits.append(f"{length}+ {suit_name}")
        if long_suits:
            parts.append("Shows " + ", ".join(long_suits) + ".")

        return " ".join(parts)

    @staticmethod
    def _generic_explanation(call_index: int) -> str:
        """Fallback explanation when no convention or probes are available."""
        if call_index == 0:
            return "Pass: no further information."
        if call_index == 1:
            return "Double: may be takeout or penalty depending on context."
        if call_index == 2:
            return "Redouble: shows additional values."

        call_str = _call_name(call_index)
        idx = call_index - 3
        level = idx // 5 + 1
        strain_idx = idx % 5
        strain_names = ["clubs", "diamonds", "hearts", "spades", "notrump"]
        strain_name = strain_names[strain_idx]

        if level == 1:
            return f"{call_str}: natural opening or response, showing {strain_name}."
        if level <= 3:
            return f"{call_str}: may be natural or conventional."
        if level == 4 and strain_idx == 4:
            return f"{call_str}: may be Blackwood (asking for aces) or quantitative."
        return f"{call_str}: natural bid at the {level}-level in {strain_name}."
