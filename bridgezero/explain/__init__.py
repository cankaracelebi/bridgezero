"""Explanation engine for BridgeZero.

Reads concept probes, matches conventions, and produces natural-language
explanations of bids with calibrated confidence.
"""

from bridgezero.explain.generator import ExplanationGenerator, Explanation
from bridgezero.explain.probe_reader import ProbeReader, ConceptReading
from bridgezero.explain.confidence import ConfidenceScorer, ConfidenceTier, ConfidenceScore
from bridgezero.explain.alert_responder import AlertResponder

__all__ = [
    "ExplanationGenerator",
    "Explanation",
    "ProbeReader",
    "ConceptReading",
    "ConfidenceScorer",
    "ConfidenceTier",
    "ConfidenceScore",
    "AlertResponder",
]
