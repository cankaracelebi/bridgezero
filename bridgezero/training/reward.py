"""Reward computation with phased evolution: DDS -> noisy DDS -> actual play."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import numpy as np

from bridgezero.engine.types import Contract, Deal, Direction, Vulnerability
from bridgezero.engine.scoring import score_contract, normalize_score

logger = logging.getLogger(__name__)

# Try to import DDS; gracefully degrade if unavailable.
try:
    from bridgezero.engine.dds_wrapper import dd_tricks, HAS_ENDPLAY
except ImportError:
    HAS_ENDPLAY = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RewardPhaseConfig:
    """Defines the boundaries between reward phases.

    Phase 1 (steps  1       .. phase1_end): DDS + Gaussian noise
    Phase 2 (steps  phase1_end .. phase2_end): mix of DDS and actual play
    Phase 3 (steps  phase2_end .. inf):     actual play outcomes only
    """
    phase1_end: int = 1000
    phase2_end: int = 3000
    dds_noise_sigma: float = 1.0   # sigma in *tricks* (scaled to score later)
    score_normalizer: float = 7600.0


# ---------------------------------------------------------------------------
# Reward computer
# ---------------------------------------------------------------------------

class RewardComputer:
    """Computes training rewards based on the current training step.

    The three phases let the learner start from a tractable (DDS)
    signal, gradually transition to the noisier but more realistic
    signal from actual self-play outcomes.

    All rewards are normalised: ``reward = score / 7600``.

    Usage::

        rc = RewardComputer()
        r = rc.compute(contract, deal, play_result_tricks, current_step,
                       vulnerability=vul)
    """

    def __init__(self, config: RewardPhaseConfig | None = None) -> None:
        self.cfg = config or RewardPhaseConfig()
        self._rng = np.random.default_rng()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def compute(
        self,
        contract: Contract | None,
        deal: Deal,
        play_result_tricks: int,
        current_step: int,
        vulnerability: Vulnerability | None = None,
    ) -> float:
        """Return a normalised reward in roughly [-1, 1].

        Args:
            contract: The final contract (``None`` if passed out).
            deal: The full deal (needed for DDS evaluation).
            play_result_tricks: Tricks taken by declarer during actual
                self-play (ignored in pure-DDS phase, but always provide it).
            current_step: Global training step number.
            vulnerability: Override vulnerability; defaults to ``deal.vulnerability``.

        Returns:
            Normalised reward from the **declarer** perspective.
        """
        if contract is None:
            # Passed out -- zero reward.
            return 0.0

        vul = vulnerability if vulnerability is not None else deal.vulnerability

        if current_step <= self.cfg.phase1_end:
            return self._phase1_dds(contract, deal, vul)
        elif current_step <= self.cfg.phase2_end:
            return self._phase2_mix(contract, deal, play_result_tricks, vul, current_step)
        else:
            return self._phase3_play(contract, play_result_tricks, vul)

    def current_phase(self, step: int) -> int:
        """Return 1, 2, or 3 for logging."""
        if step <= self.cfg.phase1_end:
            return 1
        elif step <= self.cfg.phase2_end:
            return 2
        return 3

    # -----------------------------------------------------------------
    # Phase implementations
    # -----------------------------------------------------------------

    def _phase1_dds(
        self,
        contract: Contract,
        deal: Deal,
        vul: Vulnerability,
    ) -> float:
        """Phase 1: DDS score + Gaussian noise (sigma = 1 trick)."""
        dds_tricks = self._get_dds_tricks(contract, deal)
        # Add noise in trick-space, then score the noisy result.
        noise = self._rng.normal(0.0, self.cfg.dds_noise_sigma)
        noisy_tricks = max(0, min(13, round(dds_tricks + noise)))
        raw_score = score_contract(contract, noisy_tricks, vul)
        return self._normalise(raw_score)

    def _phase2_mix(
        self,
        contract: Contract,
        deal: Deal,
        play_tricks: int,
        vul: Vulnerability,
        step: int,
    ) -> float:
        """Phase 2: linear interpolation from DDS (50%) to play (50%).

        The DDS fraction decreases linearly from 0.5 at phase1_end to
        0.0 at phase2_end, while play fraction goes from 0.5 to 1.0.
        """
        span = self.cfg.phase2_end - self.cfg.phase1_end
        progress = (step - self.cfg.phase1_end) / max(span, 1)
        dds_weight = 0.5 * (1.0 - progress)
        play_weight = 1.0 - dds_weight

        dds_tricks = self._get_dds_tricks(contract, deal)
        dds_score = score_contract(contract, dds_tricks, vul)
        play_score = score_contract(contract, play_tricks, vul)

        blended = dds_weight * dds_score + play_weight * play_score
        return self._normalise(blended)

    def _phase3_play(
        self,
        contract: Contract,
        play_tricks: int,
        vul: Vulnerability,
    ) -> float:
        """Phase 3: actual play outcomes only."""
        raw_score = score_contract(contract, play_tricks, vul)
        return self._normalise(raw_score)

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _get_dds_tricks(self, contract: Contract, deal: Deal) -> int:
        """Fetch double-dummy tricks, falling back to play_result if DDS is
        unavailable."""
        if HAS_ENDPLAY:
            try:
                return dd_tricks(deal, contract)
            except Exception:
                logger.debug("DDS evaluation failed; falling back to 6+level")
        # Crude fallback: assume contract just makes.
        return contract.tricks_needed

    def _normalise(self, raw_score: float) -> float:
        return raw_score / self.cfg.score_normalizer


# ---------------------------------------------------------------------------
# Convenience: batch reward computation
# ---------------------------------------------------------------------------

def compute_rewards_batch(
    contracts: list[Contract | None],
    deals: list[Deal],
    play_tricks: list[int],
    step: int,
    config: RewardPhaseConfig | None = None,
) -> list[float]:
    """Vectorised helper that computes rewards for a batch of games."""
    rc = RewardComputer(config)
    return [
        rc.compute(c, d, t, step)
        for c, d, t in zip(contracts, deals, play_tricks)
    ]
