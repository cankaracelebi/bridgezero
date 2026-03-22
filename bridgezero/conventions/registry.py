"""Dual convention registry: seeded (SAYC) + emergent."""

from __future__ import annotations

from typing import Optional

from bridgezero.conventions.convention import Convention


class ConventionRegistry:
    """Manages both seeded and emergent conventions.

    The registry is the central lookup structure: given an auction history and
    a candidate bid it returns the matching Convention (if any).  Seeded
    conventions (SAYC) are loaded at construction time; emergent conventions
    are added dynamically during self-play analysis.

    Resolution order when multiple conventions match:
        1. Higher ``priority`` wins.
        2. Among equal priority, ``"seeded"`` wins over ``"emergent"``.
        3. If still tied, the convention registered first wins.
    """

    def __init__(self, seeded: Optional[list[Convention]] = None) -> None:
        self._seeded: list[Convention] = list(seeded) if seeded else []
        self._emergent: list[Convention] = []
        # Build index: name -> Convention for O(1) lookup
        self._by_name: dict[str, Convention] = {}
        for c in self._seeded:
            self._by_name[c.name] = c

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(
        self,
        auction_history: list[int],
        bid: int,
    ) -> Optional[Convention]:
        """Return the best-matching Convention for *bid* given *auction_history*.

        Args:
            auction_history: List of call indices made so far (before *bid*).
            bid:             The call index of the bid to explain.

        Returns:
            The highest-priority Convention whose trigger_pattern matches and
            whose ``bid_meanings`` or ``responses`` include *bid*, or ``None``
            if no convention matches.
        """
        candidates: list[Convention] = []

        for conv in self._all():
            # The bid must be among the convention's defined bids.
            # Prefer bid_meanings (the bid itself) over responses (follow-ups).
            in_meanings = bid in conv.bid_meanings
            in_responses = bid in conv.responses
            if not in_meanings and not in_responses:
                continue
            # Empty trigger_pattern matches any auction prefix (for openings)
            if not conv.trigger_pattern:
                candidates.append(conv)
                continue
            if conv.matches_auction(auction_history, len(auction_history)):
                candidates.append(conv)

        if not candidates:
            return None

        # Sort by (priority DESC, bid_meanings preferred over responses,
        #          seeded preferred over emergent)
        def _sort_key(c: Convention) -> tuple:
            meaning_rank = 0 if bid in c.bid_meanings else 1
            source_rank = 0 if c.source == "seeded" else 1
            return (-c.priority, meaning_rank, source_rank)

        candidates.sort(key=_sort_key)
        return candidates[0]

    def detect_all(
        self,
        auction_history: list[int],
        bid: int,
    ) -> list[Convention]:
        """Return *all* matching conventions, sorted by priority descending."""
        candidates: list[Convention] = []

        for conv in self._all():
            if bid not in conv.bid_meanings and bid not in conv.responses:
                continue
            if not conv.trigger_pattern:
                candidates.append(conv)
                continue
            if conv.matches_auction(auction_history, len(auction_history)):
                candidates.append(conv)

        def _sort_key(c: Convention) -> tuple:
            meaning_rank = 0 if bid in c.bid_meanings else 1
            source_rank = 0 if c.source == "seeded" else 1
            return (-c.priority, meaning_rank, source_rank)

        candidates.sort(key=_sort_key)
        return candidates

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_emergent(self, convention: Convention) -> None:
        """Register a new emergent convention discovered from self-play.

        If a convention with the same name already exists in the emergent
        list it is replaced; seeded conventions are never overwritten.
        """
        convention.source = "emergent"
        # Replace existing emergent with same name
        self._emergent = [c for c in self._emergent if c.name != convention.name]
        self._emergent.append(convention)
        self._by_name[convention.name] = convention

    def remove_emergent(self, name: str) -> None:
        """Remove an emergent convention by name.  No-op if not found."""
        self._emergent = [c for c in self._emergent if c.name != name]
        if name in self._by_name and self._by_name[name].source == "emergent":
            del self._by_name[name]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get(self, name: str) -> Optional[Convention]:
        """Look up a convention by name."""
        return self._by_name.get(name)

    def get_all(self) -> list[Convention]:
        """Return all registered conventions (seeded + emergent)."""
        return list(self._all())

    def get_seeded(self) -> list[Convention]:
        """Return only seeded (SAYC) conventions."""
        return list(self._seeded)

    def get_emergent(self) -> list[Convention]:
        """Return only emergent conventions."""
        return list(self._emergent)

    def __len__(self) -> int:
        return len(self._seeded) + len(self._emergent)

    def __contains__(self, name: str) -> bool:
        return name in self._by_name

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_convention_card(self) -> str:
        """Export a human-readable convention card text.

        Groups conventions by category and lists their descriptions,
        trigger conditions, bid meanings, and hand requirements.
        """
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("  CONVENTION CARD")
        lines.append("=" * 60)
        lines.append("")

        # Group by broad category
        categories: dict[str, list[Convention]] = {
            "Opening Bids": [],
            "Responses to NT": [],
            "Slam Conventions": [],
            "Competitive Bidding": [],
            "Raises & Jump Bids": [],
            "Overcalls & Two-Suited": [],
            "Forcing Mechanisms": [],
            "Emergent Conventions": [],
        }

        for conv in self._all():
            if conv.source == "emergent":
                categories["Emergent Conventions"].append(conv)
            elif "opening" in conv.name or "preempt" in conv.name or "weak_two" in conv.name or "strong_2c" in conv.name or "gambling" in conv.name:
                categories["Opening Bids"].append(conv)
            elif "stayman" in conv.name or "jacoby_transfer" in conv.name:
                categories["Responses to NT"].append(conv)
            elif "blackwood" in conv.name or "gerber" in conv.name:
                categories["Slam Conventions"].append(conv)
            elif "double" in conv.name:
                categories["Competitive Bidding"].append(conv)
            elif "raise" in conv.name or "splinter" in conv.name or "limit" in conv.name:
                categories["Raises & Jump Bids"].append(conv)
            elif "michaels" in conv.name or "unusual" in conv.name:
                categories["Overcalls & Two-Suited"].append(conv)
            elif "forcing" in conv.name:
                categories["Forcing Mechanisms"].append(conv)
            else:
                categories["Opening Bids"].append(conv)

        for cat_name, convs in categories.items():
            if not convs:
                continue
            lines.append(f"--- {cat_name} ---")
            lines.append("")
            for conv in convs:
                lines.append(f"  {conv.name}")
                lines.append(f"    {conv.description}")
                if conv.bid_meanings:
                    for bid_idx, meaning in conv.bid_meanings.items():
                        call = _call_name(bid_idx)
                        lines.append(f"    {call}: {meaning}")
                lines.append(f"    Requirements: {conv.hand_constraints.describe()}")
                if conv.alertable:
                    lines.append("    ** ALERT **")
                lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _all(self) -> list[Convention]:
        """Return combined list preserving insertion order."""
        return self._seeded + self._emergent


def _call_name(idx: int) -> str:
    """Convert a call index to a human-readable string."""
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
