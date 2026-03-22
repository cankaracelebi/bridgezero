"""SAYC (Standard American Yellow Card) convention definitions.

Defines all standard SAYC conventions as Convention objects with proper
trigger patterns, hand constraints, bid meanings, and expected responses.
"""

from __future__ import annotations

from bridgezero.engine.types import Call, CallType, Strain, Suit
from bridgezero.conventions.convention import Convention, HandConstraints


# ---------------------------------------------------------------------------
# Helpers: Call indices for readability
# ---------------------------------------------------------------------------
# Pass=0, X=1, XX=2, 1C=3, 1D=4, 1H=5, 1S=6, 1NT=7,
# 2C=8, 2D=9, 2H=10, 2S=11, 2NT=12, 3C=13, 3D=14, 3H=15, 3S=16, 3NT=17,
# 4C=18, 4D=19, 4H=20, 4S=21, 4NT=22, 5C=23, 5D=24, 5H=25, 5S=26, 5NT=27,
# 6C=28, 6D=29, 6H=30, 6S=31, 6NT=32, 7C=33, 7D=34, 7H=35, 7S=36, 7NT=37

_PASS = 0
_X = 1
_XX = 2

def _bid_idx(level: int, strain: Strain) -> int:
    """Return the call index for a given level and strain."""
    return 3 + (level - 1) * 5 + strain.value

_1C = _bid_idx(1, Strain.CLUBS)       # 3
_1D = _bid_idx(1, Strain.DIAMONDS)    # 4
_1H = _bid_idx(1, Strain.HEARTS)      # 5
_1S = _bid_idx(1, Strain.SPADES)      # 6
_1NT = _bid_idx(1, Strain.NOTRUMP)    # 7
_2C = _bid_idx(2, Strain.CLUBS)       # 8
_2D = _bid_idx(2, Strain.DIAMONDS)    # 9
_2H = _bid_idx(2, Strain.HEARTS)      # 10
_2S = _bid_idx(2, Strain.SPADES)      # 11
_2NT = _bid_idx(2, Strain.NOTRUMP)    # 12
_3C = _bid_idx(3, Strain.CLUBS)       # 13
_3D = _bid_idx(3, Strain.DIAMONDS)    # 14
_3H = _bid_idx(3, Strain.HEARTS)      # 15
_3S = _bid_idx(3, Strain.SPADES)      # 16
_3NT = _bid_idx(3, Strain.NOTRUMP)    # 17
_4C = _bid_idx(4, Strain.CLUBS)       # 18
_4D = _bid_idx(4, Strain.DIAMONDS)    # 19
_4H = _bid_idx(4, Strain.HEARTS)      # 20
_4S = _bid_idx(4, Strain.SPADES)      # 21
_4NT = _bid_idx(4, Strain.NOTRUMP)    # 22
_5C = _bid_idx(5, Strain.CLUBS)       # 23
_5D = _bid_idx(5, Strain.DIAMONDS)    # 24
_5H = _bid_idx(5, Strain.HEARTS)      # 25
_5S = _bid_idx(5, Strain.SPADES)      # 26
_5NT = _bid_idx(5, Strain.NOTRUMP)    # 27
_6C = _bid_idx(6, Strain.CLUBS)       # 28
_6D = _bid_idx(6, Strain.DIAMONDS)    # 29
_6H = _bid_idx(6, Strain.HEARTS)      # 30
_6S = _bid_idx(6, Strain.SPADES)      # 31


# ---------------------------------------------------------------------------
# Convention definitions
# ---------------------------------------------------------------------------

def _opening_one_of_suit() -> list[Convention]:
    """1-level suit opening bids."""
    conventions: list[Convention] = []

    conventions.append(Convention(
        name="opening_1c",
        description="Opening 1C: 12-21 HCP, 3+ clubs (may be short).",
        trigger_pattern=[],
        bid_meanings={_1C: "12-21 HCP, 3+ clubs. May be a prepared club with "
                           "no 5-card major and no 4-card diamond suit."},
        hand_constraints=HandConstraints(
            min_hcp=12, max_hcp=21,
            min_length={Suit.CLUBS: 3},
        ),
        alertable=False,
        priority=1,
    ))

    conventions.append(Convention(
        name="opening_1d",
        description="Opening 1D: 12-21 HCP, 4+ diamonds.",
        trigger_pattern=[],
        bid_meanings={_1D: "12-21 HCP, 4+ diamonds."},
        hand_constraints=HandConstraints(
            min_hcp=12, max_hcp=21,
            min_length={Suit.DIAMONDS: 4},
        ),
        alertable=False,
        priority=1,
    ))

    conventions.append(Convention(
        name="opening_1h",
        description="Opening 1H: 12-21 HCP, 5+ hearts.",
        trigger_pattern=[],
        bid_meanings={_1H: "12-21 HCP, 5+ hearts."},
        hand_constraints=HandConstraints(
            min_hcp=12, max_hcp=21,
            min_length={Suit.HEARTS: 5},
        ),
        alertable=False,
        priority=1,
    ))

    conventions.append(Convention(
        name="opening_1s",
        description="Opening 1S: 12-21 HCP, 5+ spades.",
        trigger_pattern=[],
        bid_meanings={_1S: "12-21 HCP, 5+ spades."},
        hand_constraints=HandConstraints(
            min_hcp=12, max_hcp=21,
            min_length={Suit.SPADES: 5},
        ),
        alertable=False,
        priority=1,
    ))

    return conventions


def _opening_1nt() -> Convention:
    """1NT opening: 15-17 HCP, balanced."""
    return Convention(
        name="opening_1nt",
        description="Opening 1NT: 15-17 HCP, balanced hand.",
        trigger_pattern=[],
        bid_meanings={_1NT: "15-17 HCP, balanced hand (4-3-3-3, 4-4-3-2, "
                            "or 5-3-3-2 with a 5-card minor)."},
        hand_constraints=HandConstraints(
            min_hcp=15, max_hcp=17, balanced=True,
        ),
        alertable=False,
        priority=2,
    )


def _stayman() -> Convention:
    """Stayman: 2C response to 1NT asking for a 4-card major."""
    return Convention(
        name="stayman",
        description="Stayman: 2C after partner's 1NT, asking for a 4-card major.",
        trigger_pattern=[_1NT, None],
        bid_meanings={
            _2C: "Stayman: do you have a 4-card major? Promises 8+ HCP "
                 "and at least one 4-card major.",
        },
        hand_constraints=HandConstraints(min_hcp=8),
        responses={
            _2D: "No 4-card major.",
            _2H: "4+ hearts (may also have 4 spades).",
            _2S: "4+ spades (denies 4 hearts).",
        },
        alertable=True,
        source="seeded",
        priority=10,
    )


def _jacoby_transfer_hearts() -> Convention:
    """Jacoby transfer to hearts: 2D after partner's 1NT."""
    return Convention(
        name="jacoby_transfer_hearts",
        description="Jacoby transfer: 2D after 1NT, requesting partner bid 2H.",
        trigger_pattern=[_1NT, None],
        bid_meanings={
            _2D: "Transfer to hearts: 5+ hearts, any strength.",
        },
        hand_constraints=HandConstraints(min_length={Suit.HEARTS: 5}),
        responses={
            _2H: "Completion of the transfer (mandatory).",
            _3H: "Super-accept: 4+ hearts with maximum (17 HCP).",
        },
        alertable=True,
        source="seeded",
        priority=10,
    )


def _jacoby_transfer_spades() -> Convention:
    """Jacoby transfer to spades: 2H after partner's 1NT."""
    return Convention(
        name="jacoby_transfer_spades",
        description="Jacoby transfer: 2H after 1NT, requesting partner bid 2S.",
        trigger_pattern=[_1NT, None],
        bid_meanings={
            _2H: "Transfer to spades: 5+ spades, any strength.",
        },
        hand_constraints=HandConstraints(min_length={Suit.SPADES: 5}),
        responses={
            _2S: "Completion of the transfer (mandatory).",
            _3S: "Super-accept: 4+ spades with maximum (17 HCP).",
        },
        alertable=True,
        source="seeded",
        priority=10,
    )


def _strong_2c() -> Convention:
    """Strong 2C: game-forcing opening, 22+ HCP or 9+ tricks."""
    return Convention(
        name="strong_2c",
        description="Strong artificial 2C opening: 22+ HCP or 8.5+ tricks.",
        trigger_pattern=[],
        bid_meanings={
            _2C: "Strong, artificial, and forcing. 22+ HCP or a hand "
                 "that can take 8.5+ tricks.",
        },
        hand_constraints=HandConstraints(min_hcp=22),
        responses={
            _2D: "Waiting bid (artificial negative/neutral, 0-7 HCP).",
            _2H: "Natural positive, 8+ HCP, 5+ hearts.",
            _2S: "Natural positive, 8+ HCP, 5+ spades.",
            _2NT: "Positive, 8+ HCP, balanced.",
            _3C: "Natural positive, 8+ HCP, 5+ clubs.",
            _3D: "Natural positive, 8+ HCP, 5+ diamonds.",
        },
        alertable=True,
        source="seeded",
        priority=5,
    )


def _weak_two_hearts() -> Convention:
    """Weak 2H: 5-11 HCP, 6 hearts."""
    return Convention(
        name="weak_two_hearts",
        description="Weak two bid in hearts: 5-11 HCP, good 6-card heart suit.",
        trigger_pattern=[],
        bid_meanings={
            _2H: "Weak two: 5-11 HCP, 6 hearts, at least 2 of the top "
                 "3 honors or 3 of the top 5.",
        },
        hand_constraints=HandConstraints(
            min_hcp=5, max_hcp=11,
            min_length={Suit.HEARTS: 6}, max_length={Suit.HEARTS: 6},
        ),
        responses={
            _2NT: "Ogust or feature-asking (artificial, forcing).",
            _3H: "Preemptive raise (to play).",
            _4H: "To play.",
        },
        alertable=False,
        source="seeded",
        priority=3,
    )


def _weak_two_spades() -> Convention:
    """Weak 2S: 5-11 HCP, 6 spades."""
    return Convention(
        name="weak_two_spades",
        description="Weak two bid in spades: 5-11 HCP, good 6-card spade suit.",
        trigger_pattern=[],
        bid_meanings={
            _2S: "Weak two: 5-11 HCP, 6 spades, at least 2 of the top "
                 "3 honors or 3 of the top 5.",
        },
        hand_constraints=HandConstraints(
            min_hcp=5, max_hcp=11,
            min_length={Suit.SPADES: 6}, max_length={Suit.SPADES: 6},
        ),
        responses={
            _2NT: "Ogust or feature-asking (artificial, forcing).",
            _3S: "Preemptive raise (to play).",
            _4S: "To play.",
        },
        alertable=False,
        source="seeded",
        priority=3,
    )


def _weak_two_diamonds() -> Convention:
    """Weak 2D: 5-11 HCP, 6 diamonds."""
    return Convention(
        name="weak_two_diamonds",
        description="Weak two bid in diamonds: 5-11 HCP, good 6-card diamond suit.",
        trigger_pattern=[],
        bid_meanings={
            _2D: "Weak two: 5-11 HCP, 6 diamonds.",
        },
        hand_constraints=HandConstraints(
            min_hcp=5, max_hcp=11,
            min_length={Suit.DIAMONDS: 6}, max_length={Suit.DIAMONDS: 6},
        ),
        alertable=False,
        source="seeded",
        priority=3,
    )


def _preempt_three_level() -> list[Convention]:
    """3-level preemptive openings."""
    conventions: list[Convention] = []
    suits = [
        (Suit.CLUBS, _3C), (Suit.DIAMONDS, _3D),
        (Suit.HEARTS, _3H), (Suit.SPADES, _3S),
    ]
    for suit, bid_idx in suits:
        conventions.append(Convention(
            name=f"preempt_3{suit.symbol}",
            description=f"Preemptive 3{suit.symbol}: weak hand, 7-card {suit.name.lower()} suit.",
            trigger_pattern=[],
            bid_meanings={
                bid_idx: f"Preempt: 5-10 HCP, 7+ {suit.name.lower()}.",
            },
            hand_constraints=HandConstraints(
                min_hcp=5, max_hcp=10,
                min_length={suit: 7},
            ),
            alertable=False,
            source="seeded",
            priority=2,
        ))
    return conventions


def _preempt_four_level() -> list[Convention]:
    """4-level preemptive openings in majors."""
    conventions: list[Convention] = []
    for suit, bid_idx in [(Suit.HEARTS, _4H), (Suit.SPADES, _4S)]:
        conventions.append(Convention(
            name=f"preempt_4{suit.symbol}",
            description=f"Preemptive 4{suit.symbol}: very weak, 8+ card {suit.name.lower()} suit.",
            trigger_pattern=[],
            bid_meanings={
                bid_idx: f"Preempt: 5-10 HCP, 8+ {suit.name.lower()}.",
            },
            hand_constraints=HandConstraints(
                min_hcp=5, max_hcp=10,
                min_length={suit: 8},
            ),
            alertable=False,
            source="seeded",
            priority=2,
        ))
    return conventions


def _blackwood() -> Convention:
    """Blackwood 4NT: asking for aces when a suit has been agreed."""
    return Convention(
        name="blackwood",
        description="Blackwood 4NT: asks partner how many aces they hold.",
        trigger_pattern=[{_1C, _1D, _1H, _1S, _2C, _2D, _2H, _2S,
                          _3C, _3D, _3H, _3S}, -1],
        bid_meanings={
            _4NT: "Blackwood: how many aces do you have?",
        },
        hand_constraints=HandConstraints(min_hcp=15),
        responses={
            _5C: "0 or 4 aces.",
            _5D: "1 ace.",
            _5H: "2 aces.",
            _5S: "3 aces.",
            _5NT: "Asking for kings (after aces have been shown).",
        },
        alertable=True,
        source="seeded",
        priority=8,
    )


def _gerber() -> Convention:
    """Gerber 4C: asking for aces after a NT opening or response."""
    return Convention(
        name="gerber",
        description="Gerber: 4C directly over partner's NT bid asks for aces.",
        trigger_pattern=[{_1NT, _2NT}, None],
        bid_meanings={
            _4C: "Gerber: how many aces do you have?",
        },
        hand_constraints=HandConstraints(min_hcp=15),
        responses={
            _4D: "0 or 4 aces.",
            _4H: "1 ace.",
            _4S: "2 aces.",
            _4NT: "3 aces.",
        },
        alertable=True,
        source="seeded",
        priority=9,
    )


def _negative_double() -> Convention:
    """Negative double after partner opens 1 of a suit and RHO overcalls."""
    return Convention(
        name="negative_double",
        description="Negative double: partner opened, RHO overcalled, "
                    "double shows the unbid suits.",
        trigger_pattern=[{_1C, _1D, _1H, _1S},
                         {_1D, _1H, _1S, _2C, _2D, _2H, _2S}],
        bid_meanings={
            _X: "Negative double: shows 4+ cards in the unbid major(s), "
                "6+ HCP. Does not promise extra strength.",
        },
        hand_constraints=HandConstraints(min_hcp=6),
        alertable=True,
        source="seeded",
        priority=7,
    )


def _takeout_double() -> Convention:
    """Takeout double of an opponent's opening bid."""
    return Convention(
        name="takeout_double",
        description="Takeout double: asks partner to bid their best suit.",
        trigger_pattern=[{_1C, _1D, _1H, _1S}],
        bid_meanings={
            _X: "Takeout double: 12+ HCP, support for the unbid suits, "
                "short in opener's suit.",
        },
        hand_constraints=HandConstraints(min_hcp=12),
        alertable=False,
        source="seeded",
        priority=5,
    )


def _fourth_suit_forcing() -> Convention:
    """Fourth suit forcing: bidding the 4th suit is artificial and forcing."""
    return Convention(
        name="fourth_suit_forcing",
        description="Fourth suit forcing: bidding the 4th unbid suit is "
                    "artificial and game-forcing.",
        trigger_pattern=[{_1C, _1D, _1H, _1S}, None,
                         {_1D, _1H, _1S, _2C, _2D}, None],
        bid_meanings={},
        hand_constraints=HandConstraints(min_hcp=12),
        responses={},
        alertable=True,
        source="seeded",
        priority=6,
    )


def _new_minor_forcing() -> Convention:
    """New minor forcing after 1m - 1M - 1NT."""
    return Convention(
        name="new_minor_forcing",
        description="New minor forcing: after 1m-1M-1NT, bidding the other "
                    "minor is artificial and forcing.",
        trigger_pattern=[{_1C, _1D}, None, {_1H, _1S}, None, _1NT, None],
        bid_meanings={
            _2C: "New minor forcing (artificial): asks opener to further "
                 "describe their hand.",
            _2D: "New minor forcing (artificial): asks opener to further "
                 "describe their hand.",
        },
        hand_constraints=HandConstraints(min_hcp=11),
        alertable=True,
        source="seeded",
        priority=7,
    )


def _splinter_bids() -> list[Convention]:
    """Splinter bids: double jump in a new suit showing a singleton/void."""
    conventions: list[Convention] = []

    # After partner opens 1H, splinter bids are 3S, 4C, 4D
    for bid_idx, short_suit_name in [(_3S, "spades"), (_4C, "clubs"), (_4D, "diamonds")]:
        conventions.append(Convention(
            name=f"splinter_over_1h_{short_suit_name}",
            description=f"Splinter: jump to show singleton/void {short_suit_name} "
                        f"with 4+ hearts and game-forcing values.",
            trigger_pattern=[_1H, None],
            bid_meanings={
                bid_idx: f"Splinter: 13-16 total points, 4+ hearts, "
                         f"singleton or void in {short_suit_name}.",
            },
            hand_constraints=HandConstraints(
                min_hcp=10, max_hcp=16,
                min_length={Suit.HEARTS: 4},
            ),
            alertable=True,
            source="seeded",
            priority=8,
        ))

    # After partner opens 1S, splinter bids are 4C, 4D, 4H
    for bid_idx, short_suit_name in [(_4C, "clubs"), (_4D, "diamonds"), (_4H, "hearts")]:
        conventions.append(Convention(
            name=f"splinter_over_1s_{short_suit_name}",
            description=f"Splinter: jump to show singleton/void {short_suit_name} "
                        f"with 4+ spades and game-forcing values.",
            trigger_pattern=[_1S, None],
            bid_meanings={
                bid_idx: f"Splinter: 13-16 total points, 4+ spades, "
                         f"singleton or void in {short_suit_name}.",
            },
            hand_constraints=HandConstraints(
                min_hcp=10, max_hcp=16,
                min_length={Suit.SPADES: 4},
            ),
            alertable=True,
            source="seeded",
            priority=8,
        ))

    return conventions


def _limit_raise_major() -> list[Convention]:
    """Limit raises in major suits."""
    conventions: list[Convention] = []

    conventions.append(Convention(
        name="limit_raise_hearts",
        description="Limit raise: 3H in response to 1H, showing 10-12 points "
                    "and 3+ hearts.",
        trigger_pattern=[_1H, None],
        bid_meanings={
            _3H: "Limit raise: 10-12 points, 3+ hearts. Invitational.",
        },
        hand_constraints=HandConstraints(
            min_hcp=10, max_hcp=12,
            min_length={Suit.HEARTS: 3},
        ),
        alertable=False,
        source="seeded",
        priority=4,
    ))

    conventions.append(Convention(
        name="limit_raise_spades",
        description="Limit raise: 3S in response to 1S, showing 10-12 points "
                    "and 3+ spades.",
        trigger_pattern=[_1S, None],
        bid_meanings={
            _3S: "Limit raise: 10-12 points, 3+ spades. Invitational.",
        },
        hand_constraints=HandConstraints(
            min_hcp=10, max_hcp=12,
            min_length={Suit.SPADES: 3},
        ),
        alertable=False,
        source="seeded",
        priority=4,
    ))

    return conventions


def _opening_2nt() -> Convention:
    """2NT opening: 20-21 HCP, balanced."""
    return Convention(
        name="opening_2nt",
        description="Opening 2NT: 20-21 HCP, balanced.",
        trigger_pattern=[],
        bid_meanings={
            _2NT: "20-21 HCP, balanced hand.",
        },
        hand_constraints=HandConstraints(min_hcp=20, max_hcp=21, balanced=True),
        responses={
            _3C: "Stayman (asking for a 4-card major).",
            _3D: "Jacoby transfer to hearts.",
            _3H: "Jacoby transfer to spades.",
            _3NT: "To play.",
        },
        alertable=False,
        source="seeded",
        priority=3,
    )


def _inverted_minor_raise() -> list[Convention]:
    """Inverted minor raises: single raise is strong, jump is weak."""
    conventions: list[Convention] = []

    conventions.append(Convention(
        name="inverted_minor_raise_clubs",
        description="Inverted minor raise: 2C over 1C is strong (10+ HCP, 5+ clubs), "
                    "while 3C is weak (5-9 HCP, 5+ clubs).",
        trigger_pattern=[_1C, None],
        bid_meanings={
            _2C: "Inverted raise: 10+ HCP, 5+ clubs. Forcing for one round.",
            _3C: "Weak jump raise: 5-9 HCP, 5+ clubs. Preemptive.",
        },
        hand_constraints=HandConstraints(
            min_hcp=10, min_length={Suit.CLUBS: 5},
        ),
        alertable=True,
        source="seeded",
        priority=5,
    ))

    conventions.append(Convention(
        name="inverted_minor_raise_diamonds",
        description="Inverted minor raise: 2D over 1D is strong (10+ HCP, 4+ diamonds), "
                    "while 3D is weak (5-9 HCP, 5+ diamonds).",
        trigger_pattern=[_1D, None],
        bid_meanings={
            _2D: "Inverted raise: 10+ HCP, 4+ diamonds. Forcing for one round.",
            _3D: "Weak jump raise: 5-9 HCP, 5+ diamonds. Preemptive.",
        },
        hand_constraints=HandConstraints(
            min_hcp=10, min_length={Suit.DIAMONDS: 4},
        ),
        alertable=True,
        source="seeded",
        priority=5,
    ))

    return conventions


def _gambling_3nt() -> Convention:
    """Gambling 3NT: solid 7+ card minor, little outside."""
    return Convention(
        name="gambling_3nt",
        description="Gambling 3NT: solid running minor suit (AKQxxxx+) "
                    "with no outside ace or king.",
        trigger_pattern=[],
        bid_meanings={
            _3NT: "Gambling 3NT: solid 7+ card minor, minimal outside values.",
        },
        hand_constraints=HandConstraints(min_hcp=8, max_hcp=14),
        alertable=True,
        source="seeded",
        priority=3,
    )


def _michaels_cuebid() -> list[Convention]:
    """Michaels cuebid: direct cuebid of opponent's opening showing two-suited hand."""
    conventions: list[Convention] = []

    conventions.append(Convention(
        name="michaels_over_club",
        description="Michaels cuebid over 1C: shows both majors (5-5 or better).",
        trigger_pattern=[_1C],
        bid_meanings={
            _2C: "Michaels cuebid: 5+ hearts and 5+ spades, 8-15 HCP.",
        },
        hand_constraints=HandConstraints(
            min_hcp=8, max_hcp=15,
            min_length={Suit.HEARTS: 5, Suit.SPADES: 5},
        ),
        alertable=True,
        source="seeded",
        priority=6,
    ))

    conventions.append(Convention(
        name="michaels_over_diamond",
        description="Michaels cuebid over 1D: shows both majors (5-5 or better).",
        trigger_pattern=[_1D],
        bid_meanings={
            _2D: "Michaels cuebid: 5+ hearts and 5+ spades, 8-15 HCP.",
        },
        hand_constraints=HandConstraints(
            min_hcp=8, max_hcp=15,
            min_length={Suit.HEARTS: 5, Suit.SPADES: 5},
        ),
        alertable=True,
        source="seeded",
        priority=6,
    ))

    conventions.append(Convention(
        name="michaels_over_heart",
        description="Michaels cuebid over 1H: shows spades and a minor (5-5+).",
        trigger_pattern=[_1H],
        bid_meanings={
            _2H: "Michaels cuebid: 5+ spades and 5+ of an unspecified minor.",
        },
        hand_constraints=HandConstraints(
            min_hcp=8, max_hcp=15,
            min_length={Suit.SPADES: 5},
        ),
        alertable=True,
        source="seeded",
        priority=6,
    ))

    conventions.append(Convention(
        name="michaels_over_spade",
        description="Michaels cuebid over 1S: shows hearts and a minor (5-5+).",
        trigger_pattern=[_1S],
        bid_meanings={
            _2S: "Michaels cuebid: 5+ hearts and 5+ of an unspecified minor.",
        },
        hand_constraints=HandConstraints(
            min_hcp=8, max_hcp=15,
            min_length={Suit.HEARTS: 5},
        ),
        alertable=True,
        source="seeded",
        priority=6,
    ))

    return conventions


def _unusual_2nt() -> Convention:
    """Unusual 2NT: shows the two lowest unbid suits over opponent's opening."""
    return Convention(
        name="unusual_2nt",
        description="Unusual 2NT: direct 2NT over opponent's opening shows "
                    "5-5 in the two lowest unbid suits.",
        trigger_pattern=[{_1C, _1D, _1H, _1S}],
        bid_meanings={
            _2NT: "Unusual 2NT: 5-5+ in the two lowest unbid suits, 6-15 HCP.",
        },
        hand_constraints=HandConstraints(min_hcp=6, max_hcp=15),
        alertable=True,
        source="seeded",
        priority=6,
    )


def _responsive_double() -> Convention:
    """Responsive double: after partner doubles and RHO raises."""
    return Convention(
        name="responsive_double",
        description="Responsive double: after partner's takeout double and "
                    "RHO's raise, double shows values in the unbid suits.",
        trigger_pattern=[{_1C, _1D, _1H, _1S}, _X,
                         {_2C, _2D, _2H, _2S, _3C, _3D, _3H, _3S}],
        bid_meanings={
            _X: "Responsive double: 6-11 HCP, length in the two unbid suits. "
                "Asks partner to pick a suit.",
        },
        hand_constraints=HandConstraints(min_hcp=6, max_hcp=11),
        alertable=True,
        source="seeded",
        priority=7,
    )


def _support_double() -> Convention:
    """Support double: opener's double showing 3-card support."""
    return Convention(
        name="support_double",
        description="Support double: after 1x-1y-overcall, opener's double "
                    "shows exactly 3-card support for responder's suit.",
        trigger_pattern=[{_1C, _1D, _1H, _1S}, None, {_1H, _1S, _2C, _2D}, None,
                         {_1S, _2C, _2D, _2H, _2S}],
        bid_meanings={
            _X: "Support double: exactly 3-card support for partner's suit.",
        },
        hand_constraints=HandConstraints(min_hcp=12),
        alertable=True,
        source="seeded",
        priority=7,
    )


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

def load_sayc_conventions() -> list[Convention]:
    """Return all SAYC convention definitions.

    Returns a list of at least 30 Convention objects covering:
    - Opening bids (1-level suits, 1NT, 2NT)
    - Strong 2C opening
    - Weak two bids (2D, 2H, 2S)
    - 3-level and 4-level preempts
    - Stayman
    - Jacoby transfers (hearts and spades)
    - Blackwood
    - Gerber
    - Negative doubles
    - Takeout doubles
    - Responsive doubles
    - Support doubles
    - Fourth suit forcing
    - New minor forcing
    - Splinter bids (over 1H and 1S)
    - Limit raises in majors
    - Inverted minor raises
    - Michaels cuebid
    - Unusual 2NT
    - Gambling 3NT
    """
    conventions: list[Convention] = []

    # Opening bids
    conventions.extend(_opening_one_of_suit())          # 4 conventions
    conventions.append(_opening_1nt())                   # 1
    conventions.append(_opening_2nt())                   # 1

    # Strong and weak openings
    conventions.append(_strong_2c())                     # 1
    conventions.append(_weak_two_diamonds())             # 1
    conventions.append(_weak_two_hearts())               # 1
    conventions.append(_weak_two_spades())               # 1

    # Preempts
    conventions.extend(_preempt_three_level())           # 4
    conventions.extend(_preempt_four_level())            # 2

    # Responses to NT
    conventions.append(_stayman())                       # 1
    conventions.append(_jacoby_transfer_hearts())        # 1
    conventions.append(_jacoby_transfer_spades())        # 1

    # Slam conventions
    conventions.append(_blackwood())                     # 1
    conventions.append(_gerber())                        # 1

    # Competitive
    conventions.append(_negative_double())               # 1
    conventions.append(_takeout_double())                # 1
    conventions.append(_responsive_double())             # 1
    conventions.append(_support_double())                # 1

    # Forcing mechanisms
    conventions.append(_fourth_suit_forcing())           # 1
    conventions.append(_new_minor_forcing())             # 1

    # Raises and jumps
    conventions.extend(_splinter_bids())                 # 6
    conventions.extend(_limit_raise_major())             # 2
    conventions.extend(_inverted_minor_raise())          # 2

    # Two-suited overcalls
    conventions.extend(_michaels_cuebid())               # 4
    conventions.append(_unusual_2nt())                   # 1

    # Special openings
    conventions.append(_gambling_3nt())                  # 1

    return conventions
