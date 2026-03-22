"""Export full convention card as human-readable document."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bridgezero.conventions.registry import ConventionRegistry

from bridgezero.conventions.convention import Convention


# ---------------------------------------------------------------------------
# Category assignment
# ---------------------------------------------------------------------------

_CATEGORY_ORDER = [
    "General Approach",
    "Opening Bids",
    "Notrump Openings & Responses",
    "Two-Level Openings",
    "Preemptive Openings",
    "Slam Conventions",
    "Doubles",
    "Overcalls & Two-Suited",
    "Raises & Support",
    "Forcing Mechanisms",
    "Emergent Conventions",
]


def _categorise(conv: Convention) -> str:
    """Assign a convention card category to a Convention."""
    n = conv.name.lower()
    if conv.source == "emergent":
        return "Emergent Conventions"
    if "opening_1nt" in n or "opening_2nt" in n or "stayman" in n or "jacoby_transfer" in n:
        return "Notrump Openings & Responses"
    if "strong_2c" in n or "weak_two" in n:
        return "Two-Level Openings"
    if "preempt" in n or "gambling" in n:
        return "Preemptive Openings"
    if "blackwood" in n or "gerber" in n:
        return "Slam Conventions"
    if "double" in n:
        return "Doubles"
    if "michaels" in n or "unusual" in n:
        return "Overcalls & Two-Suited"
    if "raise" in n or "splinter" in n or "limit" in n or "inverted" in n:
        return "Raises & Support"
    if "forcing" in n:
        return "Forcing Mechanisms"
    if "opening" in n:
        return "Opening Bids"
    return "General Approach"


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


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------

class ConventionCardExporter:
    """Generates a convention card like real bridge partnerships use.

    The output follows the structure of an ACBL convention card, grouping
    bids by category and listing their meanings, constraints, and alert
    status.
    """

    def export(self, registry: "ConventionRegistry") -> str:
        """Export the full convention card as plain text.

        Args:
            registry: The convention registry containing all conventions.

        Returns:
            Multi-line string formatted as a convention card.
        """
        lines: list[str] = []
        self._header(lines)

        # Group conventions by category
        categories = self._group_by_category(registry.get_all())

        for cat_name in _CATEGORY_ORDER:
            convs = categories.get(cat_name, [])
            if not convs:
                continue
            self._section(lines, cat_name, convs)

        self._footer(lines, registry)
        return "\n".join(lines)

    def export_markdown(self, registry: "ConventionRegistry") -> str:
        """Export the full convention card in Markdown format.

        Args:
            registry: The convention registry containing all conventions.

        Returns:
            Markdown-formatted convention card.
        """
        lines: list[str] = []
        lines.append("# Convention Card")
        lines.append("")
        lines.append("**System:** SAYC (Standard American Yellow Card)")
        n_seeded = len(registry.get_seeded())
        n_emergent = len(registry.get_emergent())
        lines.append(f"**Conventions:** {n_seeded} seeded, {n_emergent} emergent")
        lines.append("")

        categories = self._group_by_category(registry.get_all())

        for cat_name in _CATEGORY_ORDER:
            convs = categories.get(cat_name, [])
            if not convs:
                continue

            lines.append(f"## {cat_name}")
            lines.append("")

            for conv in convs:
                alert_marker = " **(ALERT)**" if conv.alertable else ""
                lines.append(f"### {conv.name}{alert_marker}")
                lines.append("")
                lines.append(f"_{conv.description}_")
                lines.append("")

                if conv.bid_meanings:
                    lines.append("| Bid | Meaning |")
                    lines.append("|-----|---------|")
                    for bid_idx, meaning in sorted(conv.bid_meanings.items()):
                        bid_str = _call_name(bid_idx)
                        lines.append(f"| {bid_str} | {meaning} |")
                    lines.append("")

                if conv.responses:
                    lines.append("**Responses:**")
                    lines.append("")
                    for resp_idx, meaning in sorted(conv.responses.items()):
                        resp_str = _call_name(resp_idx)
                        lines.append(f"- **{resp_str}**: {meaning}")
                    lines.append("")

                lines.append(f"**Requirements:** {conv.hand_constraints.describe()}")
                lines.append("")

        # Summary
        lines.append("---")
        lines.append("")
        lines.append(f"*Total conventions: {n_seeded + n_emergent} "
                      f"({n_seeded} seeded, {n_emergent} emergent)*")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _group_by_category(
        conventions: list[Convention],
    ) -> dict[str, list[Convention]]:
        """Group conventions into categories."""
        categories: dict[str, list[Convention]] = {}
        for conv in conventions:
            cat = _categorise(conv)
            categories.setdefault(cat, []).append(conv)
        return categories

    @staticmethod
    def _header(lines: list[str]) -> None:
        lines.append("=" * 64)
        lines.append("  CONVENTION CARD")
        lines.append("  System: SAYC (Standard American Yellow Card)")
        lines.append("=" * 64)
        lines.append("")

    def _section(
        self,
        lines: list[str],
        category: str,
        conventions: list[Convention],
    ) -> None:
        lines.append("-" * 64)
        lines.append(f"  {category.upper()}")
        lines.append("-" * 64)
        lines.append("")

        for conv in conventions:
            alert = "  [ALERT]" if conv.alertable else ""
            source = f"  [{conv.source}]" if conv.source == "emergent" else ""
            lines.append(f"  {conv.name}{alert}{source}")
            lines.append(f"    {conv.description}")
            lines.append("")

            for bid_idx in sorted(conv.bid_meanings.keys()):
                bid_str = _call_name(bid_idx)
                meaning = conv.bid_meanings[bid_idx]
                lines.append(f"    {bid_str:>5s}  {meaning}")

            if conv.responses:
                lines.append("    Responses:")
                for resp_idx in sorted(conv.responses.keys()):
                    resp_str = _call_name(resp_idx)
                    meaning = conv.responses[resp_idx]
                    lines.append(f"    {resp_str:>5s}  {meaning}")

            lines.append(f"    Hand: {conv.hand_constraints.describe()}")
            lines.append("")

    @staticmethod
    def _footer(lines: list[str], registry: "ConventionRegistry") -> None:
        n_seeded = len(registry.get_seeded())
        n_emergent = len(registry.get_emergent())
        lines.append("=" * 64)
        lines.append(f"  Total: {n_seeded + n_emergent} conventions "
                      f"({n_seeded} seeded, {n_emergent} emergent)")
        lines.append("=" * 64)
