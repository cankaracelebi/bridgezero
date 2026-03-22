"""Natural language explanation templates for bids.

Provides ~60 templates covering all common bidding situations.  Templates
are keyed by a situation identifier and contain placeholders filled by
concept-probe readings.

Placeholder syntax:
    ``{hcp}``           -- HCP range string (e.g. "13-15")
    ``{suit}``          -- primary suit name (e.g. "hearts")
    ``{length}``        -- primary suit length (e.g. "5+")
    ``{shape}``         -- hand shape description (e.g. "balanced")
    ``{convention}``    -- convention name
    ``{detail}``        -- extra detail from probes
    ``{bid}``           -- the bid itself (e.g. "1S")
    ``{strain}``        -- strain name (e.g. "notrump")
    ``{partner_bid}``   -- partner's previous bid
    ``{opponent_bid}``  -- opponent's bid
    ``{aces}``          -- number of aces
    ``{short_suit}``    -- short suit for splinter
    ``{confidence}``    -- confidence qualifier (e.g. "likely", "possibly")
"""

from __future__ import annotations

from typing import Optional


# ---------------------------------------------------------------------------
# Template definitions
# ---------------------------------------------------------------------------

TEMPLATES: dict[str, str] = {
    # --- Natural suit openings ---
    "open_1_suit": (
        "{bid}: Opening bid showing {hcp} HCP with {length} {suit}."
    ),
    "open_1_minor_short": (
        "{bid}: May be a short {suit} (3 cards). Shows {hcp} HCP, "
        "no 5-card major, possibly no 4-card diamond suit."
    ),
    "open_1_major": (
        "{bid}: Opening bid promising {length} {suit} and {hcp} HCP."
    ),

    # --- Notrump bids ---
    "open_1nt": (
        "1NT: Shows a balanced hand with {hcp} HCP."
    ),
    "open_2nt": (
        "2NT: Shows a balanced hand with {hcp} HCP."
    ),
    "response_nt": (
        "{bid}: Natural notrump response showing {hcp} HCP, {shape} hand."
    ),
    "rebid_nt": (
        "{bid}: Notrump rebid, narrowing the hand to {hcp} HCP, {shape}."
    ),
    "raise_nt": (
        "{bid}: Raise to {bid}, inviting game with {hcp} HCP."
    ),

    # --- Raises ---
    "single_raise": (
        "{bid}: Single raise of partner's {suit}, showing {hcp} HCP and "
        "{length} {suit} support."
    ),
    "limit_raise": (
        "{bid}: Limit raise in {suit} -- invitational, {hcp} HCP, "
        "{length} {suit}."
    ),
    "game_raise": (
        "{bid}: Game raise in {suit}, showing {hcp} HCP with "
        "{length} {suit} support."
    ),
    "preemptive_raise": (
        "{bid}: Preemptive raise in {suit} -- weak hand with good "
        "trump support ({length} {suit})."
    ),

    # --- Stayman ---
    "stayman_ask": (
        "2C: Stayman convention -- asks partner for a 4-card major. "
        "Responder holds {hcp} HCP with at least one 4-card major."
    ),
    "stayman_deny": (
        "2D: No 4-card major (Stayman response)."
    ),
    "stayman_hearts": (
        "2H: I have 4+ hearts (Stayman response). May also have 4 spades."
    ),
    "stayman_spades": (
        "2S: I have 4+ spades, denying 4 hearts (Stayman response)."
    ),

    # --- Jacoby Transfers ---
    "transfer_hearts": (
        "2D: Jacoby transfer to hearts -- requests partner bid 2H. "
        "Transferor has {length} hearts."
    ),
    "transfer_spades": (
        "2H: Jacoby transfer to spades -- requests partner bid 2S. "
        "Transferor has {length} spades."
    ),
    "transfer_accept": (
        "{bid}: Accepts the transfer (mandatory)."
    ),
    "super_accept": (
        "{bid}: Super-accept of the transfer with 4+ card support "
        "and a maximum hand."
    ),

    # --- Strong 2C ---
    "strong_2c_open": (
        "2C: Strong, artificial, forcing. Shows {hcp} HCP or a hand "
        "that can take 8.5+ tricks."
    ),
    "strong_2c_waiting": (
        "2D: Waiting (negative/neutral response to 2C). 0-7 HCP."
    ),
    "strong_2c_positive": (
        "{bid}: Positive response to 2C, showing {hcp} HCP and "
        "{length} {suit}."
    ),

    # --- Weak twos ---
    "weak_two": (
        "{bid}: Weak two -- {hcp} HCP with a {length}-card {suit} suit. "
        "Preemptive, not forcing."
    ),

    # --- Preempts ---
    "preempt_3": (
        "{bid}: Three-level preempt -- weak hand ({hcp} HCP) with "
        "{length} {suit}."
    ),
    "preempt_4": (
        "{bid}: Four-level preempt -- weak hand ({hcp} HCP) with "
        "{length} {suit}."
    ),

    # --- Blackwood ---
    "blackwood_ask": (
        "4NT: Blackwood -- asking partner for the number of aces."
    ),
    "blackwood_0_or_4": (
        "5C: 0 or 4 aces (Blackwood response)."
    ),
    "blackwood_1": (
        "5D: 1 ace (Blackwood response)."
    ),
    "blackwood_2": (
        "5H: 2 aces (Blackwood response)."
    ),
    "blackwood_3": (
        "5S: 3 aces (Blackwood response)."
    ),
    "blackwood_kings": (
        "5NT: Asking for kings (after Blackwood)."
    ),

    # --- Gerber ---
    "gerber_ask": (
        "4C: Gerber -- asking partner for aces (over NT)."
    ),
    "gerber_0_or_4": (
        "4D: 0 or 4 aces (Gerber response)."
    ),
    "gerber_1": (
        "4H: 1 ace (Gerber response)."
    ),
    "gerber_2": (
        "4S: 2 aces (Gerber response)."
    ),
    "gerber_3": (
        "4NT: 3 aces (Gerber response)."
    ),

    # --- Doubles ---
    "takeout_double": (
        "Double: Takeout double of {opponent_bid}. Shows {hcp} HCP with "
        "support for the unbid suits and shortness in opener's suit."
    ),
    "negative_double": (
        "Double: Negative double -- shows 4+ cards in the unbid major(s), "
        "{hcp} HCP. Partner opened, RHO overcalled."
    ),
    "responsive_double": (
        "Double: Responsive double -- after partner's takeout double and "
        "opponent's raise. Shows {hcp} HCP, length in unbid suits."
    ),
    "support_double": (
        "Double: Support double -- opener shows exactly 3-card support "
        "for responder's suit."
    ),
    "penalty_double": (
        "Double: Penalty double, expecting to defeat the contract. "
        "Strong holdings in the opponents' suit."
    ),

    # --- Redouble ---
    "redouble_strength": (
        "Redouble: Shows {hcp} HCP. The partnership has the balance "
        "of power."
    ),
    "redouble_sos": (
        "Redouble: SOS redouble -- asking partner to pick another suit."
    ),

    # --- Pass ---
    "pass_nothing_to_say": (
        "Pass: Nothing further to add at this point."
    ),
    "pass_weak": (
        "Pass: Too weak to act ({hcp} HCP)."
    ),
    "pass_no_fit": (
        "Pass: No fit for partner's suit and no good alternative bid."
    ),
    "pass_forcing_pass": (
        "Pass: Forcing pass -- suggests defending if doubled, or allows "
        "partner to continue."
    ),
    "pass_trap": (
        "Pass: Trap pass -- strong hand but hoping to penalise opponents later."
    ),

    # --- Splinter ---
    "splinter": (
        "{bid}: Splinter bid -- game-forcing raise of partner's {suit} "
        "with a singleton or void in {short_suit}. Shows {hcp} total points."
    ),

    # --- Forcing mechanisms ---
    "fourth_suit_forcing": (
        "{bid}: Fourth suit forcing -- artificial and game-forcing. "
        "Asks opener to further describe their hand."
    ),
    "new_minor_forcing": (
        "{bid}: New minor forcing -- artificial, asking opener to clarify "
        "their hand after a 1NT rebid. Shows {hcp} HCP."
    ),

    # --- Two-suited overcalls ---
    "michaels_cuebid": (
        "{bid}: Michaels cuebid -- shows a two-suited hand (5-5 or better). "
        "{detail}"
    ),
    "unusual_2nt": (
        "2NT: Unusual 2NT -- shows 5-5 or better in the two lowest unbid "
        "suits. {hcp} HCP."
    ),

    # --- Inverted minor raises ---
    "inverted_minor_strong": (
        "{bid}: Inverted minor raise (strong) -- {hcp} HCP, {length} {suit}. "
        "Forcing for one round."
    ),
    "inverted_minor_weak": (
        "{bid}: Weak jump raise in {suit} -- preemptive with {length} {suit} "
        "support."
    ),

    # --- Gambling 3NT ---
    "gambling_3nt": (
        "3NT: Gambling 3NT -- solid running minor suit (AKQxxxx+) with "
        "minimal outside values."
    ),

    # --- Emergent / generic ---
    "emergent_convention": (
        "{bid}: Emergent convention '{convention}'. {detail}"
    ),
    "generic_natural": (
        "{bid}: Natural bid showing {suit} with {hcp} HCP."
    ),
    "generic_unknown": (
        "{bid}: Meaning uncertain. {confidence} shows {detail}"
    ),
}


# ---------------------------------------------------------------------------
# Template selection
# ---------------------------------------------------------------------------

def _call_name(idx: int) -> str:
    """Convert a call index to a string like '1S', '2NT', 'Pass', etc."""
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


def _strain_name(idx: int) -> str:
    """Return the suit/strain name from a bid call index."""
    if idx < 3:
        return ""
    strain_idx = (idx - 3) % 5
    return ["clubs", "diamonds", "hearts", "spades", "notrump"][strain_idx]


def select_template(
    bid_index: int,
    convention_name: Optional[str],
    probe_concepts: dict[str, object],
) -> str:
    """Select the most appropriate template key for a bid.

    Args:
        bid_index:       Call index of the bid to explain.
        convention_name: Name of the matched convention, or None.
        probe_concepts:  Concept readings from the ProbeReader.

    Returns:
        A key into :data:`TEMPLATES`.
    """
    # Pass
    if bid_index == 0:
        hcp = _extract_hcp_value(probe_concepts)
        if hcp is not None and hcp < 6:
            return "pass_weak"
        return "pass_nothing_to_say"

    # Double
    if bid_index == 1:
        if convention_name == "negative_double":
            return "negative_double"
        if convention_name == "responsive_double":
            return "responsive_double"
        if convention_name == "support_double":
            return "support_double"
        if convention_name == "takeout_double":
            return "takeout_double"
        return "penalty_double"

    # Redouble
    if bid_index == 2:
        return "redouble_strength"

    # Convention-specific templates
    if convention_name:
        cn = convention_name.lower()
        if "stayman" in cn:
            return "stayman_ask"
        if "jacoby_transfer_hearts" in cn:
            return "transfer_hearts"
        if "jacoby_transfer_spades" in cn:
            return "transfer_spades"
        if "strong_2c" in cn:
            return "strong_2c_open"
        if "blackwood" in cn:
            return "blackwood_ask"
        if "gerber" in cn:
            return "gerber_ask"
        if "weak_two" in cn:
            return "weak_two"
        if "preempt_3" in cn:
            return "preempt_3"
        if "preempt_4" in cn:
            return "preempt_4"
        if "splinter" in cn:
            return "splinter"
        if "fourth_suit" in cn:
            return "fourth_suit_forcing"
        if "new_minor" in cn:
            return "new_minor_forcing"
        if "michaels" in cn:
            return "michaels_cuebid"
        if "unusual_2nt" in cn:
            return "unusual_2nt"
        if "inverted_minor" in cn and "weak" not in cn:
            return "inverted_minor_strong"
        if "gambling" in cn:
            return "gambling_3nt"
        if "limit_raise" in cn:
            return "limit_raise"
        if "opening_1nt" in cn:
            return "open_1nt"
        if "opening_2nt" in cn:
            return "open_2nt"
        if "opening_1" in cn:
            strain = _strain_name(bid_index)
            if strain in ("hearts", "spades"):
                return "open_1_major"
            return "open_1_suit"
        if "emergent" in cn:
            return "emergent_convention"

    # Bid-level heuristics (no convention matched)
    level = (bid_index - 3) // 5 + 1
    strain_idx = (bid_index - 3) % 5

    if strain_idx == 4:  # NT
        if level == 1:
            return "open_1nt"
        if level == 2:
            return "open_2nt"
        return "response_nt"

    if level == 1:
        return "open_1_suit"

    return "generic_natural"


# ---------------------------------------------------------------------------
# Template filling
# ---------------------------------------------------------------------------

def _extract_hcp_value(probe_concepts: dict) -> Optional[int]:
    """Extract an approximate HCP value from probe concepts."""
    reading = probe_concepts.get("hcp_range")
    if reading is None:
        return None
    # Handle both ConceptReading and raw int
    if hasattr(reading, "value"):
        bucket = reading.value
    elif isinstance(reading, (int, float)):
        bucket = int(reading)
    else:
        return None
    # Map bucket to approximate midpoint
    midpoints = [2, 6, 9, 12, 14, 17, 19, 22]
    if 0 <= bucket < len(midpoints):
        return midpoints[bucket]
    return None


def _extract_hcp_range(probe_concepts: dict) -> str:
    """Extract HCP range string from probe concepts."""
    reading = probe_concepts.get("hcp_range")
    if reading is None:
        return "unknown"
    if hasattr(reading, "label"):
        return reading.label
    return str(reading)


def fill_template(
    template_key: str,
    probe_concepts: dict,
    bid_index: int,
    auction_history: Optional[list[int]] = None,
) -> str:
    """Fill a template with concrete values from probes and auction context.

    Args:
        template_key:    Key into :data:`TEMPLATES`.
        probe_concepts:  ``{concept_name: ConceptReading or raw_value}``.
        bid_index:       Call index of the bid being explained.
        auction_history: Previous call indices (for context).

    Returns:
        Filled-in English explanation string.
    """
    template = TEMPLATES.get(template_key, TEMPLATES["generic_natural"])
    bid_str = _call_name(bid_index)
    strain = _strain_name(bid_index)

    # HCP
    hcp_str = _extract_hcp_range(probe_concepts)

    # Primary suit length
    length_str = "4+"
    if strain and strain != "notrump":
        length_key = f"{strain}_length"
        reading = probe_concepts.get(length_key)
        if reading is not None:
            val = reading.value if hasattr(reading, "value") else int(reading)
            length_str = f"{val}+" if val >= 4 else str(val)

    # Shape
    shape_str = "balanced" if _concept_flag(probe_concepts, "is_balanced") else "unbalanced"

    # Convention name
    conv_str = ""
    conv_reading = probe_concepts.get("convention_id")
    if conv_reading is not None:
        if hasattr(conv_reading, "label"):
            conv_str = conv_reading.label
        else:
            conv_str = str(conv_reading)

    # Aces
    aces_str = "unknown"
    ace_reading = probe_concepts.get("ace_count")
    if ace_reading is not None:
        val = ace_reading.value if hasattr(ace_reading, "value") else int(ace_reading)
        aces_str = str(val)

    # Detail string (collected from notable probes)
    detail_parts: list[str] = []
    if _concept_flag(probe_concepts, "has_void"):
        detail_parts.append("void in a side suit")
    if _concept_flag(probe_concepts, "has_singleton"):
        detail_parts.append("singleton in a side suit")
    if _concept_flag(probe_concepts, "slam_interest"):
        detail_parts.append("slam interest")
    detail_str = "; ".join(detail_parts) if detail_parts else ""

    # Short suit (for splinter)
    short_suit_str = "a side suit"
    if detail_parts:
        short_suit_str = detail_parts[0] if "void" in detail_parts[0] or "singleton" in detail_parts[0] else short_suit_str

    # Partner and opponent bids
    partner_bid_str = ""
    opponent_bid_str = ""
    if auction_history:
        if len(auction_history) >= 2:
            partner_bid_str = _call_name(auction_history[-2])
        if len(auction_history) >= 1:
            opponent_bid_str = _call_name(auction_history[-1])

    # Confidence qualifier
    confidence_str = "likely"
    if probe_concepts.get("_confidence"):
        conf = probe_concepts["_confidence"]
        if isinstance(conf, float):
            if conf >= 0.9:
                confidence_str = ""
            elif conf >= 0.7:
                confidence_str = "likely"
            else:
                confidence_str = "possibly"

    try:
        return template.format(
            bid=bid_str,
            hcp=hcp_str,
            suit=strain or "a suit",
            length=length_str,
            shape=shape_str,
            convention=conv_str,
            detail=detail_str,
            strain=strain or "notrump",
            partner_bid=partner_bid_str,
            opponent_bid=opponent_bid_str,
            aces=aces_str,
            short_suit=short_suit_str,
            confidence=confidence_str,
        )
    except KeyError:
        # If a placeholder is missing, return the template with what we have
        return template


def _concept_flag(concepts: dict, name: str) -> bool:
    """Check if a binary concept is True."""
    reading = concepts.get(name)
    if reading is None:
        return False
    if hasattr(reading, "value"):
        return reading.value == 1
    return bool(reading)
