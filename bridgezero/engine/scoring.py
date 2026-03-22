"""Bridge scoring: IMP (primary) and Matchpoint (evaluation only)."""

from __future__ import annotations

from bridgezero.engine.types import (
    Contract,
    DoubledState,
    Pair,
    Strain,
    Vulnerability,
)

# IMP conversion table: difference → IMPs
# Index i means "difference in range [IMP_THRESHOLDS[i], IMP_THRESHOLDS[i+1])"
IMP_THRESHOLDS = [
    20, 50, 90, 130, 170, 220, 270, 320, 370, 430,
    500, 600, 750, 900, 1100, 1300, 1500, 1750, 2000, 2250,
    2500, 3000, 3500, 4000,
]


def score_contract(
    contract: Contract,
    tricks_taken: int,
    vulnerability: Vulnerability,
) -> int:
    """Calculate the raw score for a contract given tricks taken.

    Positive = declaring side scores, negative = defending side scores.
    """
    if contract is None:
        return 0

    vul = vulnerability.is_vulnerable(contract.declarer.pair)
    level = contract.level
    strain = contract.strain
    doubled = contract.doubled
    needed = contract.tricks_needed
    made = tricks_taken - needed  # overtricks if positive, undertricks if negative

    if made < 0:
        # Undertricks (defending side scores)
        return -_undertrick_penalty(-made, vul, doubled)

    # Contract made
    trick_score = _trick_score(level, strain, doubled)
    bonus = _bonus(level, strain, trick_score, made, vul, doubled)

    return trick_score + bonus


def _trick_score(level: int, strain: Strain, doubled: DoubledState) -> int:
    """Base trick score for the contracted tricks."""
    if strain == Strain.NOTRUMP:
        base = 40 + 30 * (level - 1)
    elif strain in (Strain.HEARTS, Strain.SPADES):
        base = 30 * level
    else:  # minors
        base = 20 * level

    if doubled == DoubledState.DOUBLED:
        base *= 2
    elif doubled == DoubledState.REDOUBLED:
        base *= 4

    return base


def _bonus(
    level: int,
    strain: Strain,
    trick_score: int,
    overtricks: int,
    vul: bool,
    doubled: DoubledState,
) -> int:
    """All bonuses: partscore, game, slam, overtricks, insult."""
    bonus = 0

    # Game vs partscore bonus
    if trick_score >= 100:
        bonus += 500 if vul else 300  # game bonus
    else:
        bonus += 50  # partscore bonus

    # Slam bonuses
    if level == 6:
        bonus += 750 if vul else 500
    elif level == 7:
        bonus += 1500 if vul else 1000

    # Overtrick bonus
    if doubled == DoubledState.UNDOUBLED:
        if strain in (Strain.HEARTS, Strain.SPADES, Strain.NOTRUMP):
            bonus += 30 * overtricks
        else:
            bonus += 20 * overtricks
    elif doubled == DoubledState.DOUBLED:
        bonus += overtricks * (200 if vul else 100)
    else:  # redoubled
        bonus += overtricks * (400 if vul else 200)

    # Insult bonus (for making doubled/redoubled)
    if doubled == DoubledState.DOUBLED:
        bonus += 50
    elif doubled == DoubledState.REDOUBLED:
        bonus += 100

    return bonus


def _undertrick_penalty(undertricks: int, vul: bool, doubled: DoubledState) -> int:
    """Penalty for going down."""
    if doubled == DoubledState.UNDOUBLED:
        return undertricks * (100 if vul else 50)

    if doubled == DoubledState.DOUBLED:
        if vul:
            # 200 for first, 300 for each subsequent
            if undertricks == 1:
                return 200
            return 200 + 300 * (undertricks - 1)
        else:
            # 100, 200, 200, 300, 300, ...
            if undertricks == 1:
                return 100
            if undertricks <= 3:
                return 100 + 200 * (undertricks - 1)
            return 100 + 200 * 2 + 300 * (undertricks - 3)

    # Redoubled: double the doubled penalty
    return 2 * _undertrick_penalty(undertricks, vul, DoubledState.DOUBLED)


def score_to_imps(score_diff: int) -> int:
    """Convert a score difference to IMPs using the standard WBF table.

    score_diff: NS_score - EW_score (positive favors NS).
    Returns IMPs (positive favors the side with higher score).
    """
    if score_diff == 0:
        return 0

    sign = 1 if score_diff > 0 else -1
    diff = abs(score_diff)

    for i, threshold in enumerate(IMP_THRESHOLDS):
        if diff < threshold:
            return sign * i

    return sign * len(IMP_THRESHOLDS)


def normalize_score(score: int) -> float:
    """Normalize raw score to [-1, 1] range for RL reward.

    Uses z = score / 7600 (matching bridge bidding baseline papers).
    7600 is approximately the maximum possible score.
    """
    return score / 7600.0


def matchpoint_percentage(score: int, other_scores: list[int]) -> float:
    """Calculate matchpoint percentage for a score against other pairs' scores.

    Args:
        score: This pair's score.
        other_scores: All other pairs' scores (NOT including self).

    Returns percentage [0.0, 1.0].
    """
    if not other_scores:
        return 0.5

    n = len(other_scores)
    better = sum(1 for s in other_scores if score > s)
    tied = sum(1 for s in other_scores if score == s)
    return (2 * better + tied) / (2 * n)
