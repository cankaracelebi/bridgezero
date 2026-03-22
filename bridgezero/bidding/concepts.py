"""Bridge concept definitions and ground truth extraction for probe supervision.

Defines ~60 concepts spanning hand evaluation, suit properties, distribution
patterns, honor texture, controls, and bid-meaning attributes.  Each concept
carries a ground-truth extraction function that maps a Hand (or auction context)
to an integer class label.  These labels supervise the concept probes that
observe -- but do not constrain -- the bidding network's latent representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from bridgezero.engine.types import Hand, Suit, Rank, Card


# ---------------------------------------------------------------------------
# Concept definition container
# ---------------------------------------------------------------------------

@dataclass
class ConceptDef:
    """One concept that a probe will learn to predict.

    Attributes:
        name:        Unique identifier, e.g. ``"hcp_range"`` or ``"spades_length"``.
        num_classes: How many discrete bins the concept has.
        category:    Human-readable grouping for display / analysis.
        extract:     ``(Hand) -> int``  Maps a hand to a class label **or**
                     ``None`` for concepts derivable only from auction context.
        description: Short prose explanation.
    """
    name: str
    num_classes: int
    category: str
    extract: Optional[Callable[[Hand], int]]
    description: str


# ---------------------------------------------------------------------------
# Hand-level extraction helpers
# ---------------------------------------------------------------------------

_HCP_EDGES = [0, 4, 8, 11, 13, 16, 18, 20]  # 8 buckets

def _hcp_bucket(hcp: int) -> int:
    """Map raw HCP (0-37) to one of 8 buckets."""
    for i, edge in enumerate(_HCP_EDGES):
        if hcp < edge:
            return max(i - 1, 0)
    return len(_HCP_EDGES) - 1


def _suit_length_class(length: int) -> int:
    """Map suit length 0..13 to 8 classes (0-6 identity, 7+ capped)."""
    return min(length, 7)


def _suit_quality(hand: Hand, suit: Suit) -> int:
    """Rate a suit's quality: 0=poor, 1=fair, 2=good.

    Based on honor density: count honors (A,K,Q,J,T) present in the suit
    relative to its length.
    """
    cards = hand.cards_in_suit(suit)
    length = len(cards)
    if length == 0:
        return 0
    honors = sum(1 for c in cards if c.rank >= Rank.TEN)
    density = honors / length
    if density >= 0.6 and honors >= 3:
        return 2  # good
    if density >= 0.3 and honors >= 2:
        return 1  # fair
    return 0  # poor


def _honor_texture(hand: Hand, suit: Suit) -> int:
    """Classify honor texture: 0=scattered, 1=tenace, 2=solid.

    * Solid: top honors are consecutive (e.g. AKQ, KQJ).
    * Tenace: have A without K, or K without Q  (non-touching honors).
    * Scattered: everything else (or no honors).
    """
    cards = hand.cards_in_suit(suit)
    ranks = sorted((c.rank for c in cards), reverse=True)
    if not ranks:
        return 0  # scattered / empty

    honor_ranks = [r for r in ranks if r >= Rank.TEN]
    if len(honor_ranks) < 2:
        return 0  # scattered

    # Check solid: top N honors are consecutive
    is_solid = all(
        honor_ranks[i] - honor_ranks[i + 1] == 1
        for i in range(len(honor_ranks) - 1)
    )
    if is_solid:
        return 2

    # Check tenace: have ace without king, or king without queen
    rank_set = set(honor_ranks)
    has_tenace = (
        (Rank.ACE in rank_set and Rank.KING not in rank_set)
        or (Rank.KING in rank_set and Rank.QUEEN not in rank_set)
    )
    if has_tenace:
        return 1

    return 0  # scattered


def _distribution_points(hand: Hand) -> int:
    """Standard distribution points: void=3, singleton=2, doubleton=1."""
    pts = 0
    for suit in Suit:
        length = hand.suit_length(suit)
        if length == 0:
            pts += 3
        elif length == 1:
            pts += 2
        elif length == 2:
            pts += 1
    return pts


def _total_points_bucket(hand: Hand) -> int:
    """HCP + distribution points, mapped to same 8-bucket scale as HCP."""
    return _hcp_bucket(hand.hcp() + _distribution_points(hand))


def _losing_trick_count(hand: Hand) -> int:
    """Classic losing-trick count (LTC).

    For each suit, count losers among the top 3 (or fewer) cards:
    - In a suit of length N, consider min(N, 3) cards.
    - Ace covers the 1st position, King the 2nd, Queen the 3rd.
    Clamp to 0-12.
    """
    ltc = 0
    for suit in Suit:
        cards = hand.cards_in_suit(suit)  # sorted high to low
        length = len(cards)
        if length == 0:
            continue
        positions = min(length, 3)
        ranks_present = {c.rank for c in cards}
        losers = positions
        if Rank.ACE in ranks_present and positions >= 1:
            losers -= 1
        if Rank.KING in ranks_present and positions >= 2:
            losers -= 1
        if Rank.QUEEN in ranks_present and positions >= 3:
            losers -= 1
        ltc += losers
    return min(ltc, 12)


def _ace_count(hand: Hand) -> int:
    return sum(1 for c in hand if c.rank == Rank.ACE)


def _king_count(hand: Hand) -> int:
    return sum(1 for c in hand if c.rank == Rank.KING)


def _is_balanced(hand: Hand) -> int:
    return int(hand.is_balanced())


def _is_semi_balanced(hand: Hand) -> int:
    """4-3-3-3, 4-4-3-2, or 5-3-3-2."""
    d = sorted(hand.distribution())
    return int(d in ([2, 3, 3, 5], [2, 3, 4, 4], [3, 3, 3, 4], [2, 3, 3, 5]))


def _is_one_suited(hand: Hand) -> int:
    """Has a suit with 6+ cards."""
    return int(any(hand.suit_length(s) >= 6 for s in Suit))


def _is_two_suited(hand: Hand) -> int:
    """Has two suits with 4+ cards and none with 6+."""
    fours_plus = sum(1 for s in Suit if hand.suit_length(s) >= 4)
    sixes_plus = sum(1 for s in Suit if hand.suit_length(s) >= 6)
    return int(fours_plus >= 2 and sixes_plus == 0)


def _has_void(hand: Hand) -> int:
    return int(any(hand.suit_length(s) == 0 for s in Suit))


def _has_singleton(hand: Hand) -> int:
    return int(any(hand.suit_length(s) == 1 for s in Suit))


def _longest_suit(hand: Hand) -> int:
    """Index of the longest suit (0=C,1=D,2=H,3=S). Ties broken by rank order (highest suit wins)."""
    best_suit = Suit.CLUBS
    best_len = hand.suit_length(Suit.CLUBS)
    for s in (Suit.DIAMONDS, Suit.HEARTS, Suit.SPADES):
        length = hand.suit_length(s)
        if length >= best_len:
            best_len = length
            best_suit = s
    return int(best_suit)


def _suit_honor_count(hand: Hand, suit: Suit) -> int:
    """Count honors (A,K,Q,J,T) in a suit, capped at 5."""
    return min(sum(1 for c in hand.cards_in_suit(suit) if c.rank >= Rank.TEN), 5)


def _suit_hcp(hand: Hand, suit: Suit) -> int:
    """HCP in a single suit, capped at 10 -> 5 buckets (0,1-2,3-4,5-7,8+)."""
    pts = sum(c.rank.hcp for c in hand.cards_in_suit(suit))
    if pts == 0:
        return 0
    if pts <= 2:
        return 1
    if pts <= 4:
        return 2
    if pts <= 7:
        return 3
    return 4


def _quick_tricks(hand: Hand) -> int:
    """Approximate quick trick count (0-8, capped at 8).

    Per suit: AK=2, AQ=1.5, A=1, KQ=1, Kx=0.5 (rounded).
    Returns integer after rounding up half-tricks.
    """
    qt_half = 0
    for suit in Suit:
        ranks = {c.rank for c in hand.cards_in_suit(suit)}
        length = len(ranks)
        if Rank.ACE in ranks and Rank.KING in ranks:
            qt_half += 4  # 2 QT
        elif Rank.ACE in ranks and Rank.QUEEN in ranks:
            qt_half += 3  # 1.5 QT
        elif Rank.ACE in ranks:
            qt_half += 2  # 1 QT
        elif Rank.KING in ranks and Rank.QUEEN in ranks:
            qt_half += 2  # 1 QT
        elif Rank.KING in ranks and length >= 2:
            qt_half += 1  # 0.5 QT
    # Convert half-QTs to integer classes (0..8)
    return min(qt_half // 2, 8)


def _control_count(hand: Hand) -> int:
    """A=2, K=1, total controls.  Capped at 12 -> mapped to 7 classes (0-5,6+)."""
    total = _ace_count(hand) * 2 + _king_count(hand)
    return min(total, 6)


def _has_five_card_major(hand: Hand) -> int:
    """Whether the hand has 5+ hearts or 5+ spades."""
    return int(hand.suit_length(Suit.HEARTS) >= 5 or hand.suit_length(Suit.SPADES) >= 5)


def _has_four_card_major(hand: Hand) -> int:
    """Whether the hand has 4+ hearts or 4+ spades."""
    return int(hand.suit_length(Suit.HEARTS) >= 4 or hand.suit_length(Suit.SPADES) >= 4)


def _major_suit_count(hand: Hand) -> int:
    """Total major-suit cards (spades + hearts), capped at 10 -> 4 classes (0-3,4-5,6-7,8+)."""
    total = hand.suit_length(Suit.SPADES) + hand.suit_length(Suit.HEARTS)
    if total <= 3:
        return 0
    if total <= 5:
        return 1
    if total <= 7:
        return 2
    return 3


def _minor_suit_count(hand: Hand) -> int:
    """Total minor-suit cards (diamonds + clubs), same 4 classes."""
    total = hand.suit_length(Suit.DIAMONDS) + hand.suit_length(Suit.CLUBS)
    if total <= 3:
        return 0
    if total <= 5:
        return 1
    if total <= 7:
        return 2
    return 3


def _queen_count(hand: Hand) -> int:
    return sum(1 for c in hand if c.rank == Rank.QUEEN)


def _jack_count(hand: Hand) -> int:
    return sum(1 for c in hand if c.rank == Rank.JACK)


def _has_stopper_nt(hand: Hand, suit: Suit) -> int:
    """Whether the hand has a stopper in the suit for NT purposes.

    Stopper = Ax+, Kxx+, Qxxx+, or Jxxxx+.
    """
    cards = hand.cards_in_suit(suit)
    length = len(cards)
    if length == 0:
        return 0
    ranks = {c.rank for c in cards}
    if Rank.ACE in ranks:
        return 1
    if Rank.KING in ranks and length >= 3:
        return 1
    if Rank.QUEEN in ranks and length >= 4:
        return 1
    if Rank.JACK in ranks and length >= 5:
        return 1
    return 0


def _opener_strength(hand: Hand) -> int:
    """Classify opening strength: 0=sub-opening, 1=minimum, 2=intermediate, 3=strong, 4=very_strong.

    Based on HCP + distributional factors.
    """
    tp = hand.hcp() + _distribution_points(hand)
    if tp < 12:
        return 0
    if tp <= 14:
        return 1
    if tp <= 17:
        return 2
    if tp <= 20:
        return 3
    return 4


def _shape_class(hand: Hand) -> int:
    """Classify hand shape pattern into 6 classes:
    0=4333, 1=4432, 2=5332, 3=5-4+, 4=6+card, 5=7+card.
    """
    d = sorted(hand.distribution(), reverse=True)
    if d == [4, 3, 3, 3]:
        return 0
    if d == [4, 4, 3, 2]:
        return 1
    if d == [5, 3, 3, 2]:
        return 2
    if d[0] >= 7:
        return 5
    if d[0] >= 6:
        return 4
    # Anything else with max 5: 5-4+
    return 3


# ---------------------------------------------------------------------------
# Convention / bid-meaning IDs  (30 classes)
# ---------------------------------------------------------------------------

CONVENTION_NAMES: list[str] = [
    "natural",                   # 0
    "stayman",                   # 1
    "jacoby_transfer_hearts",    # 2
    "jacoby_transfer_spades",    # 3
    "minor_suit_transfer",       # 4
    "blackwood",                 # 5
    "roman_key_card_1430",       # 6
    "roman_key_card_3014",       # 7
    "gerber",                    # 8
    "jacoby_2nt",                # 9
    "splinter",                  # 10
    "michaels_cuebid",           # 11
    "unusual_2nt",               # 12
    "negative_double",           # 13
    "responsive_double",         # 14
    "support_double",            # 15
    "takeout_double",            # 16
    "cuebid_control",            # 17
    "fourth_suit_forcing",       # 18
    "new_minor_forcing",         # 19
    "drury",                     # 20
    "lebensohl",                 # 21
    "gambling_3nt",              # 22
    "weak_two",                  # 23
    "preempt_three",             # 24
    "preempt_four",              # 25
    "strong_2c",                 # 26
    "inverted_minor_raise",      # 27
    "limit_raise",               # 28
    "other",                     # 29
]
NUM_CONVENTIONS = len(CONVENTION_NAMES)


# ---------------------------------------------------------------------------
# Build the master concept list
# ---------------------------------------------------------------------------

def _build_concept_defs() -> list[ConceptDef]:
    """Construct the full list of ~60 ConceptDef objects."""
    defs: list[ConceptDef] = []

    # 1. HCP range  (1 concept, 8 classes)
    defs.append(ConceptDef(
        name="hcp_range",
        num_classes=8,
        category="hand",
        extract=lambda h: _hcp_bucket(h.hcp()),
        description="High-card points bucketed into 8 ranges.",
    ))

    # 2. Suit lengths  (4 concepts x 8 classes = 32 classes)
    _suit_names = {Suit.SPADES: "spades", Suit.HEARTS: "hearts",
                   Suit.DIAMONDS: "diamonds", Suit.CLUBS: "clubs"}
    for suit, sname in _suit_names.items():
        defs.append(ConceptDef(
            name=f"{sname}_length",
            num_classes=8,
            category="suit",
            extract=(lambda h, _s=suit: _suit_length_class(h.suit_length(_s))),
            description=f"Number of {sname} (0-6 direct, 7+ capped).",
        ))

    # 3. Suit quality  (4 concepts x 3 classes)
    for suit, sname in _suit_names.items():
        defs.append(ConceptDef(
            name=f"{sname}_quality",
            num_classes=3,
            category="suit",
            extract=(lambda h, _s=suit: _suit_quality(h, _s)),
            description=f"Quality of {sname} holding: poor / fair / good.",
        ))

    # 4. Honor texture per suit  (4 concepts x 3 classes)
    for suit, sname in _suit_names.items():
        defs.append(ConceptDef(
            name=f"{sname}_honor_texture",
            num_classes=3,
            category="honor",
            extract=(lambda h, _s=suit: _honor_texture(h, _s)),
            description=f"Honor texture in {sname}: scattered / tenace / solid.",
        ))

    # 5. Hand pattern flags  (6 concepts x 2 classes each)
    defs.extend([
        ConceptDef("is_balanced", 2, "pattern", _is_balanced,
                   "Whether the hand is balanced (4333/4432/5332)."),
        ConceptDef("is_semi_balanced", 2, "pattern", _is_semi_balanced,
                   "Whether the hand is semi-balanced."),
        ConceptDef("is_one_suited", 2, "pattern", _is_one_suited,
                   "Whether the hand has a 6+ card suit."),
        ConceptDef("is_two_suited", 2, "pattern", _is_two_suited,
                   "Whether the hand has two 4+ card suits (no 6-carder)."),
        ConceptDef("has_void", 2, "pattern", _has_void,
                   "Whether the hand has a void."),
        ConceptDef("has_singleton", 2, "pattern", _has_singleton,
                   "Whether the hand has a singleton."),
    ])

    # 6. Controls  (2 concepts: ace_count 0-4, king_count 0-4 => 5 classes each)
    defs.append(ConceptDef(
        name="ace_count", num_classes=5, category="control",
        extract=_ace_count, description="Number of aces (0-4).",
    ))
    defs.append(ConceptDef(
        name="king_count", num_classes=5, category="control",
        extract=_king_count, description="Number of kings (0-4).",
    ))

    # 7. Losing trick count  (1 concept, 13 classes 0-12)
    defs.append(ConceptDef(
        name="losing_trick_count", num_classes=13, category="hand",
        extract=_losing_trick_count,
        description="Classic losing-trick count (0-12).",
    ))

    # 8. Total points (HCP + distribution)  (1 concept, 8 classes)
    defs.append(ConceptDef(
        name="total_points", num_classes=8, category="hand",
        extract=_total_points_bucket,
        description="HCP + distribution points, 8 buckets.",
    ))

    # 9. Longest suit  (1 concept, 4 classes)
    defs.append(ConceptDef(
        name="longest_suit", num_classes=4, category="hand",
        extract=_longest_suit,
        description="Which suit is longest (0=C,1=D,2=H,3=S, ties to highest).",
    ))

    # 10. Distribution points raw bucket  (1 concept, 8 classes same scale)
    defs.append(ConceptDef(
        name="distribution_points", num_classes=8, category="hand",
        extract=lambda h: min(_distribution_points(h), 7),
        description="Distribution points (void=3,sing=2,dbl=1) capped at 7.",
    ))

    # 11. Per-suit honor count  (4 concepts x 6 classes: 0-5)
    for suit, sname in _suit_names.items():
        defs.append(ConceptDef(
            name=f"{sname}_honor_count",
            num_classes=6,
            category="honor",
            extract=(lambda h, _s=suit: _suit_honor_count(h, _s)),
            description=f"Number of honors (A-T) in {sname} (0-5).",
        ))

    # 12. Per-suit HCP bucket  (4 concepts x 5 classes)
    for suit, sname in _suit_names.items():
        defs.append(ConceptDef(
            name=f"{sname}_hcp",
            num_classes=5,
            category="suit",
            extract=(lambda h, _s=suit: _suit_hcp(h, _s)),
            description=f"HCP in {sname}, 5 buckets.",
        ))

    # 13. Quick tricks  (1 concept, 9 classes 0-8)
    defs.append(ConceptDef(
        name="quick_tricks", num_classes=9, category="control",
        extract=_quick_tricks,
        description="Quick trick count (0-8).",
    ))

    # 14. Control count A=2 K=1  (1 concept, 7 classes 0-6+)
    defs.append(ConceptDef(
        name="control_count", num_classes=7, category="control",
        extract=_control_count,
        description="Controls (A=2, K=1), 7 classes (0-5, 6+).",
    ))

    # 15. Has five-card major  (1 binary concept)
    defs.append(ConceptDef(
        name="has_five_card_major", num_classes=2, category="pattern",
        extract=_has_five_card_major,
        description="Whether the hand has 5+ hearts or 5+ spades.",
    ))

    # 16. Has four-card major  (1 binary concept)
    defs.append(ConceptDef(
        name="has_four_card_major", num_classes=2, category="pattern",
        extract=_has_four_card_major,
        description="Whether the hand has 4+ hearts or 4+ spades.",
    ))

    # 17. Major suit card count  (1 concept, 4 classes)
    defs.append(ConceptDef(
        name="major_suit_count", num_classes=4, category="pattern",
        extract=_major_suit_count,
        description="Total major-suit cards (4 buckets).",
    ))

    # 18. Minor suit card count  (1 concept, 4 classes)
    defs.append(ConceptDef(
        name="minor_suit_count", num_classes=4, category="pattern",
        extract=_minor_suit_count,
        description="Total minor-suit cards (4 buckets).",
    ))

    # 19. Queen count (0-4)  (1 concept, 5 classes)
    defs.append(ConceptDef(
        name="queen_count", num_classes=5, category="control",
        extract=_queen_count,
        description="Number of queens (0-4).",
    ))

    # 20. Jack count (0-4)  (1 concept, 5 classes)
    defs.append(ConceptDef(
        name="jack_count", num_classes=5, category="control",
        extract=_jack_count,
        description="Number of jacks (0-4).",
    ))

    # 21. Per-suit NT stopper  (4 binary concepts)
    for suit, sname in _suit_names.items():
        defs.append(ConceptDef(
            name=f"{sname}_stopper",
            num_classes=2,
            category="control",
            extract=(lambda h, _s=suit: _has_stopper_nt(h, _s)),
            description=f"Whether the hand has an NT stopper in {sname}.",
        ))

    # 22. Opener strength  (1 concept, 5 classes)
    defs.append(ConceptDef(
        name="opener_strength", num_classes=5, category="hand",
        extract=_opener_strength,
        description="Opening strength class: sub/min/inter/strong/vstrong.",
    ))

    # 23. Shape class  (1 concept, 6 classes)
    defs.append(ConceptDef(
        name="shape_class", num_classes=6, category="pattern",
        extract=_shape_class,
        description="Hand shape class: 4333/4432/5332/5-4+/6+/7+.",
    ))

    # 24. Has doubleton  (1 binary concept)
    defs.append(ConceptDef(
        name="has_doubleton", num_classes=2, category="pattern",
        extract=lambda h: int(any(h.suit_length(s) == 2 for s in Suit)),
        description="Whether the hand has a doubleton.",
    ))

    # 25. Longest suit length  (1 concept, 8 classes same as suit lengths)
    defs.append(ConceptDef(
        name="longest_suit_length", num_classes=8, category="hand",
        extract=lambda h: _suit_length_class(max(h.suit_length(s) for s in Suit)),
        description="Length of the longest suit (0-6, 7+ capped).",
    ))

    # -----------------------------------------------------------------------
    # Bid-meaning concepts (extract = None; labels come from auction context)
    # -----------------------------------------------------------------------

    # 11. Bid properties  (7 binary concepts)
    for bname in ("is_forcing", "is_game_forcing", "is_invitational",
                   "is_signoff", "is_artificial", "is_natural", "is_preemptive"):
        defs.append(ConceptDef(
            name=bname, num_classes=2, category="bid_meaning",
            extract=None,
            description=f"Whether the bid is {bname.replace('is_', '').replace('_', ' ')}.",
        ))

    # 12. Convention ID  (1 concept, 30 classes)
    defs.append(ConceptDef(
        name="convention_id", num_classes=NUM_CONVENTIONS, category="convention",
        extract=None,
        description="Which convention the bid belongs to (30 classes).",
    ))

    # 13. Preferred strain  (1 concept, 5 classes: C/D/H/S/NT)
    defs.append(ConceptDef(
        name="preferred_strain", num_classes=5, category="strategy",
        extract=None,
        description="Strain preference implied by the bid (C/D/H/S/NT).",
    ))

    # 14. Slam / control flags  (2 binary concepts)
    defs.append(ConceptDef(
        name="slam_interest", num_classes=2, category="strategy",
        extract=None,
        description="Whether the bid expresses slam interest.",
    ))
    defs.append(ConceptDef(
        name="control_asking", num_classes=2, category="strategy",
        extract=None,
        description="Whether the bid is asking for controls.",
    ))

    return defs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

CONCEPT_DEFS: list[ConceptDef] = _build_concept_defs()
"""Master list of all concept definitions (~60)."""

NUM_CONCEPTS: int = len(CONCEPT_DEFS)
"""Total number of concepts."""

# Quick look-up by name
_NAME_TO_DEF: dict[str, ConceptDef] = {c.name: c for c in CONCEPT_DEFS}


def get_concept(name: str) -> ConceptDef:
    """Retrieve a ConceptDef by name."""
    return _NAME_TO_DEF[name]


def extract_all_hand_concepts(hand: Hand) -> dict[str, int]:
    """Run every hand-extractable concept on *hand* and return name -> label.

    Concepts whose ``extract`` is ``None`` (bid-meaning) are skipped.
    """
    result: dict[str, int] = {}
    for cdef in CONCEPT_DEFS:
        if cdef.extract is not None:
            result[cdef.name] = cdef.extract(hand)
    return result


def hand_concept_indices() -> list[int]:
    """Return indices into CONCEPT_DEFS for hand-extractable concepts."""
    return [i for i, c in enumerate(CONCEPT_DEFS) if c.extract is not None]


def bid_meaning_concept_indices() -> list[int]:
    """Return indices into CONCEPT_DEFS for bid-meaning concepts (extract is None)."""
    return [i for i, c in enumerate(CONCEPT_DEFS) if c.extract is None]
