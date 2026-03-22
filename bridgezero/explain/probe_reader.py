"""Read and decode concept probe predictions into structured form."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from bridgezero.bidding.concepts import CONCEPT_DEFS, ConceptDef
from bridgezero.engine.types import Suit


# ---------------------------------------------------------------------------
# ConceptReading
# ---------------------------------------------------------------------------

@dataclass
class ConceptReading:
    """A decoded reading from a single concept probe.

    Attributes:
        concept_name: Name of the concept (e.g. ``"hcp_range"``).
        value:        Predicted class index.
        confidence:   Confidence (probability) of the predicted class.
        raw_logits:   Full logit vector from the probe, if available.
        label:        Human-readable label for the predicted class.
        category:     Category of the concept (``"hand"``, ``"suit"``, etc.).
    """
    concept_name: str
    value: int
    confidence: float
    raw_logits: Optional[np.ndarray] = None
    label: str = ""
    category: str = ""


# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------

_HCP_LABELS = ["0-3", "4-7", "8-10", "11-12", "13-15", "16-17", "18-19", "20+"]

_SUIT_LENGTH_LABELS = ["0", "1", "2", "3", "4", "5", "6", "7+"]

_QUALITY_LABELS = ["poor", "fair", "good"]

_TEXTURE_LABELS = ["scattered", "tenace", "solid"]

_BOOL_LABELS = ["no", "yes"]

_SUIT_NAMES = ["clubs", "diamonds", "hearts", "spades"]

_STRAIN_LABELS = ["clubs", "diamonds", "hearts", "spades", "notrump"]

_LTC_LABELS = [str(i) for i in range(13)]  # 0-12


def _get_label_map(concept_name: str, num_classes: int) -> list[str]:
    """Return the label map for a concept, or generate numeric labels."""
    if concept_name == "hcp_range":
        return _HCP_LABELS
    if concept_name == "total_points":
        return _HCP_LABELS  # same bucket scheme
    if concept_name == "distribution_points":
        return [str(i) for i in range(8)]
    if concept_name.endswith("_length"):
        return _SUIT_LENGTH_LABELS
    if concept_name.endswith("_quality"):
        return _QUALITY_LABELS
    if concept_name.endswith("_honor_texture"):
        return _TEXTURE_LABELS
    if concept_name == "losing_trick_count":
        return _LTC_LABELS
    if concept_name == "ace_count":
        return ["0", "1", "2", "3", "4"]
    if concept_name == "king_count":
        return ["0", "1", "2", "3", "4"]
    if concept_name == "longest_suit":
        return _SUIT_NAMES
    if concept_name == "preferred_strain":
        return _STRAIN_LABELS
    if num_classes == 2:
        return _BOOL_LABELS
    # Convention ID or other multi-class
    return [str(i) for i in range(num_classes)]


# ---------------------------------------------------------------------------
# ProbeReader
# ---------------------------------------------------------------------------

class ProbeReader:
    """Converts raw probe outputs to human-readable concepts.

    Probe outputs can be provided in two formats:
    1. **Logit dicts**: ``{concept_name: np.ndarray}`` where each array has
       shape ``(num_classes,)`` containing raw logits.
    2. **Prediction dicts**: ``{concept_name: int}`` where each value is the
       predicted class index.

    The reader normalises both formats into structured ``ConceptReading``
    objects with human-readable labels and confidence scores.
    """

    def __init__(self) -> None:
        # Build concept lookup
        self._defs: dict[str, ConceptDef] = {c.name: c for c in CONCEPT_DEFS}

    def read(self, probe_outputs: dict) -> dict[str, ConceptReading]:
        """Convert raw probe outputs to structured readings.

        Args:
            probe_outputs: Either ``{name: np.ndarray_of_logits}`` or
                           ``{name: int_class_prediction}``.

        Returns:
            ``{concept_name: ConceptReading}`` for every concept in the input.
        """
        readings: dict[str, ConceptReading] = {}

        for name, output in probe_outputs.items():
            cdef = self._defs.get(name)
            num_classes = cdef.num_classes if cdef else 2
            category = cdef.category if cdef else "unknown"

            if isinstance(output, np.ndarray):
                reading = self._from_logits(name, output, num_classes, category)
            elif isinstance(output, (int, np.integer)):
                reading = self._from_prediction(name, int(output), num_classes, category)
            elif isinstance(output, float):
                # Treat as a single probability for binary concepts
                pred = 1 if output >= 0.5 else 0
                conf = output if pred == 1 else 1.0 - output
                labels = _get_label_map(name, num_classes)
                label = labels[pred] if pred < len(labels) else str(pred)
                reading = ConceptReading(
                    concept_name=name,
                    value=pred,
                    confidence=conf,
                    label=label,
                    category=category,
                )
            else:
                # Unknown format: treat as integer
                reading = self._from_prediction(
                    name, int(output), num_classes, category
                )

            readings[name] = reading

        return readings

    def read_top_k(
        self,
        probe_outputs: dict[str, np.ndarray],
        k: int = 3,
    ) -> dict[str, list[ConceptReading]]:
        """Read the top-k predictions for each concept.

        Args:
            probe_outputs: ``{name: logits_array}``.
            k:             Number of top predictions per concept.

        Returns:
            ``{concept_name: [ConceptReading, ...]}``, sorted by confidence desc.
        """
        results: dict[str, list[ConceptReading]] = {}

        for name, logits in probe_outputs.items():
            if not isinstance(logits, np.ndarray):
                continue

            cdef = self._defs.get(name)
            num_classes = cdef.num_classes if cdef else len(logits)
            category = cdef.category if cdef else "unknown"
            labels = _get_label_map(name, num_classes)

            # Softmax
            exp_logits = np.exp(logits - logits.max())
            probs = exp_logits / exp_logits.sum()

            top_indices = np.argsort(probs)[::-1][:k]
            readings: list[ConceptReading] = []
            for idx in top_indices:
                label = labels[idx] if idx < len(labels) else str(idx)
                readings.append(ConceptReading(
                    concept_name=name,
                    value=int(idx),
                    confidence=float(probs[idx]),
                    raw_logits=logits,
                    label=label,
                    category=category,
                ))
            results[name] = readings

        return results

    def summarise(
        self,
        readings: dict[str, ConceptReading],
        min_confidence: float = 0.5,
    ) -> str:
        """Produce a concise English summary of the probe readings.

        Only includes readings above the confidence threshold.

        Args:
            readings:       Output of :meth:`read`.
            min_confidence: Minimum confidence to include in the summary.

        Returns:
            Multi-line English summary.
        """
        lines: list[str] = []

        # Group by category
        by_cat: dict[str, list[ConceptReading]] = {}
        for reading in readings.values():
            if reading.confidence >= min_confidence:
                by_cat.setdefault(reading.category, []).append(reading)

        cat_order = ["hand", "suit", "honor", "pattern", "control",
                     "bid_meaning", "convention", "strategy", "unknown"]

        for cat in cat_order:
            items = by_cat.get(cat, [])
            if not items:
                continue

            cat_label = cat.replace("_", " ").title()
            parts: list[str] = []
            for r in sorted(items, key=lambda x: -x.confidence):
                conf_pct = int(r.confidence * 100)
                parts.append(f"{r.concept_name}={r.label} ({conf_pct}%)")
            lines.append(f"  {cat_label}: {', '.join(parts)}")

        return "\n".join(lines) if lines else "  No confident readings."

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _from_logits(
        name: str,
        logits: np.ndarray,
        num_classes: int,
        category: str,
    ) -> ConceptReading:
        """Build a ConceptReading from a logits array."""
        exp_logits = np.exp(logits - logits.max())
        probs = exp_logits / exp_logits.sum()
        pred = int(np.argmax(probs))
        conf = float(probs[pred])

        labels = _get_label_map(name, num_classes)
        label = labels[pred] if pred < len(labels) else str(pred)

        return ConceptReading(
            concept_name=name,
            value=pred,
            confidence=conf,
            raw_logits=logits,
            label=label,
            category=category,
        )

    @staticmethod
    def _from_prediction(
        name: str,
        pred: int,
        num_classes: int,
        category: str,
    ) -> ConceptReading:
        """Build a ConceptReading from an integer prediction (no logits)."""
        labels = _get_label_map(name, num_classes)
        label = labels[pred] if pred < len(labels) else str(pred)

        return ConceptReading(
            concept_name=name,
            value=pred,
            confidence=1.0,  # no logits => assume certain
            label=label,
            category=category,
        )
