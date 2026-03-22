"""Curriculum learning: progressive difficulty.

Controls deal generation difficulty over the course of training:

  Early  (difficulty 0.0 - 0.3): balanced hands, high HCP, no voids.
  Mid    (difficulty 0.3 - 0.7): standard random deals.
  Late   (difficulty 0.7 - 1.0): adversarial deals with tricky distributions,
         slam hands, sacrifice opportunities, deceptive shapes.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Callable, Optional

from bridgezero.engine.types import (
    Card,
    Deal,
    Direction,
    Hand,
    Rank,
    Suit,
    Vulnerability,
)
from bridgezero.engine.deck import deal_random, full_deck

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deal generators for different difficulty levels
# ---------------------------------------------------------------------------

def _generate_easy_deal(rng: random.Random) -> Deal:
    """Generate an 'easy' deal: balanced hands with decent HCP.

    Both partnerships get reasonable hands (10-16 HCP each, mostly balanced).
    This avoids wild distributions and passed-out deals.
    """
    for _ in range(100):  # retry until we get a suitable deal
        deal = deal_random(
            dealer=Direction(rng.randint(0, 3)),
            vulnerability=Vulnerability(rng.randint(0, 3)),
            rng=rng,
        )
        # Check all hands are reasonable
        hcps = [deal.hands[d].hcp() for d in Direction]
        if all(8 <= h <= 20 for h in hcps):
            # At least one hand should be opening strength
            if any(h >= 12 for h in hcps):
                return deal
    # Fallback: just return a random deal
    return deal_random(rng=rng)


def _generate_normal_deal(rng: random.Random) -> Deal:
    """Generate a standard random deal with no constraints."""
    return deal_random(
        dealer=Direction(rng.randint(0, 3)),
        vulnerability=Vulnerability(rng.randint(0, 3)),
        rng=rng,
    )


def _generate_hard_deal(rng: random.Random) -> Deal:
    """Generate a 'hard' deal: tricky distributions, slams, sacrifices.

    Favours deals with extreme shapes, slam-level hands, or sacrifice
    potential (one side can make game but the other can profitably
    sacrifice).
    """
    deal_type = rng.random()

    if deal_type < 0.3:
        return _generate_slam_deal(rng)
    elif deal_type < 0.6:
        return _generate_distributional_deal(rng)
    else:
        return _generate_sacrifice_deal(rng)


def _generate_slam_deal(rng: random.Random) -> Deal:
    """Generate a deal where slam is likely for one partnership.

    One partnership gets 30+ combined HCP with good fits.
    """
    for _ in range(200):
        deal = deal_random(rng=rng)
        ns_hcp = deal.hands[Direction.NORTH].hcp() + deal.hands[Direction.SOUTH].hcp()
        ew_hcp = deal.hands[Direction.EAST].hcp() + deal.hands[Direction.WEST].hcp()

        if ns_hcp >= 30 or ew_hcp >= 30:
            deal.dealer = Direction(rng.randint(0, 3))
            deal.vulnerability = Vulnerability(rng.randint(0, 3))
            return deal

    return deal_random(rng=rng)


def _generate_distributional_deal(rng: random.Random) -> Deal:
    """Generate a deal with extreme distributions (voids, long suits).

    At least one hand has a 7+ card suit or a void.
    """
    for _ in range(200):
        deal = deal_random(rng=rng)
        for d in Direction:
            hand = deal.hands[d]
            dist = hand.distribution()
            if max(dist) >= 7 or min(dist) == 0:
                deal.dealer = Direction(rng.randint(0, 3))
                deal.vulnerability = Vulnerability(rng.randint(0, 3))
                return deal

    return deal_random(rng=rng)


def _generate_sacrifice_deal(rng: random.Random) -> Deal:
    """Generate a deal where one side wants to sacrifice.

    Both sides have good fits in different suits; high-level competitive
    bidding is expected.
    """
    for _ in range(200):
        deal = deal_random(rng=rng)
        # Check for double fits: NS has a fit AND EW has a fit
        ns_n = deal.hands[Direction.NORTH]
        ns_s = deal.hands[Direction.SOUTH]
        ew_e = deal.hands[Direction.EAST]
        ew_w = deal.hands[Direction.WEST]

        ns_has_fit = any(
            ns_n.suit_length(s) + ns_s.suit_length(s) >= 9
            for s in Suit
        )
        ew_has_fit = any(
            ew_e.suit_length(s) + ew_w.suit_length(s) >= 9
            for s in Suit
        )

        if ns_has_fit and ew_has_fit:
            deal.dealer = Direction(rng.randint(0, 3))
            deal.vulnerability = Vulnerability(rng.randint(0, 3))
            return deal

    return deal_random(rng=rng)


# ---------------------------------------------------------------------------
# CurriculumScheduler
# ---------------------------------------------------------------------------

class CurriculumScheduler:
    """Controls training difficulty over time.

    The difficulty ramps linearly from 0.0 to 1.0 over the course of
    training.  The deal generator changes based on difficulty:

      - [0.0, 0.3): Easy deals only.
      - [0.3, 0.7): Mix of easy and normal deals (linear interpolation).
      - [0.7, 1.0]: Mix of normal and hard deals.

    Args:
        total_steps: Total training steps (difficulty reaches 1.0 at the end).
        warmup_steps: Steps at minimum difficulty before ramping.
        seed: Random seed.
    """

    def __init__(
        self,
        total_steps: int = 10000,
        warmup_steps: int = 500,
        seed: int | None = None,
    ) -> None:
        self.total_steps = max(total_steps, 1)
        self.warmup_steps = warmup_steps
        self.rng = random.Random(seed)

    def get_difficulty(self, step: int) -> float:
        """Map a training step to difficulty level [0.0, 1.0].

        Constant at 0.0 during warmup, then linear ramp to 1.0.
        """
        if step < self.warmup_steps:
            return 0.0
        effective = step - self.warmup_steps
        max_effective = self.total_steps - self.warmup_steps
        return min(effective / max(max_effective, 1), 1.0)

    def get_deal_generator(self, step: int) -> Callable[[], Deal]:
        """Return a deal generator callable for the current difficulty.

        The returned callable takes no arguments and produces a Deal.
        """
        difficulty = self.get_difficulty(step)
        rng = self.rng

        def generate() -> Deal:
            return self._generate_deal(difficulty, rng)

        return generate

    def generate_deal(self, step: int) -> Deal:
        """Generate a single deal at the difficulty for *step*."""
        difficulty = self.get_difficulty(step)
        return self._generate_deal(difficulty, self.rng)

    def generate_deals(self, step: int, n: int) -> list[Deal]:
        """Generate n deals at the current difficulty."""
        gen = self.get_deal_generator(step)
        return [gen() for _ in range(n)]

    # -----------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------

    @staticmethod
    def _generate_deal(difficulty: float, rng: random.Random) -> Deal:
        """Generate a deal based on the difficulty level."""
        r = rng.random()

        if difficulty < 0.3:
            # Early: mostly easy
            if r < 0.8:
                return _generate_easy_deal(rng)
            else:
                return _generate_normal_deal(rng)

        elif difficulty < 0.7:
            # Mid: transition from easy to normal
            # Linear interpolation: at d=0.3 -> 80% easy; at d=0.7 -> 0% easy
            easy_prob = max(0.0, 0.8 * (0.7 - difficulty) / 0.4)
            if r < easy_prob:
                return _generate_easy_deal(rng)
            else:
                return _generate_normal_deal(rng)

        else:
            # Late: mix of normal and hard
            # At d=0.7 -> 0% hard; at d=1.0 -> 60% hard
            hard_prob = min(1.0, 0.6 * (difficulty - 0.7) / 0.3)
            if r < hard_prob:
                return _generate_hard_deal(rng)
            else:
                return _generate_normal_deal(rng)

    # -----------------------------------------------------------------
    # Display
    # -----------------------------------------------------------------

    def summary(self, step: int) -> str:
        """Describe the current curriculum state."""
        d = self.get_difficulty(step)
        if d < 0.3:
            phase = "Early (easy deals)"
        elif d < 0.7:
            phase = "Mid (transitioning to normal)"
        else:
            phase = "Late (including hard deals)"
        return f"Curriculum: step={step}, difficulty={d:.2f}, phase={phase}"
