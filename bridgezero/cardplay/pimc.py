"""Perfect Information Monte Carlo: sample consistent worlds from beliefs."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import numpy as np

from bridgezero.engine.types import Card, Direction, Hand, Suit, Rank

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PIMCConfig:
    num_samples: int = 100
    max_rejection_attempts: int = 500  # per sample


# ---------------------------------------------------------------------------
# PIMC Sampler
# ---------------------------------------------------------------------------

class PIMCSampler:
    """Sample possible world states from a belief distribution.

    Given a belief distribution over hidden-card locations and the set
    of visible cards, produce ``num_samples`` full 4-hand deals that
    are *consistent* with:

    1. Visible cards remain in their known hands.
    2. Hidden cards are distributed according to belief probabilities.
    3. Each hand has the correct number of remaining cards.
    4. All 52 cards appear exactly once (no duplicates).
    5. Cards already played are not placed in any hand.

    Sampling strategy
    -----------------
    For each sample, hidden cards are assigned one at a time using the
    belief distribution, corrected to maintain feasibility (hands must
    not exceed their remaining capacity).  This is a *sequential
    proportional assignment* which is faster and more reliable than
    rejection sampling for large numbers of hidden cards.
    """

    def __init__(self, config: PIMCConfig | None = None) -> None:
        self.cfg = config or PIMCConfig()
        self._rng = np.random.default_rng()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def sample_worlds(
        self,
        belief_dist: torch.Tensor,
        visible_cards: torch.Tensor,
        hand_sizes: dict[Direction, int],
        visible_hands: dict[Direction, torch.Tensor],
        cards_played: torch.Tensor | None = None,
        num_samples: int | None = None,
    ) -> torch.Tensor:
        """Sample consistent world states.

        Args:
            belief_dist: (52, 2) tensor of P(card in LHO), P(card in RHO).
                Only entries for hidden cards are used; visible cards'
                rows are ignored.
            visible_cards: (52,) binary tensor -- 1 for cards whose
                location is known.
            hand_sizes: remaining number of cards each direction should
                hold (including visible cards already placed).
            visible_hands: {Direction: (52,) binary tensor} -- known
                cards for each hand.
            cards_played: (52,) binary tensor of cards already played
                (not in any hand).  If None, inferred from visible
                information.
            num_samples: override for self.cfg.num_samples.

        Returns:
            (num_samples, 4, 52) binary tensor.  Each sample is a full
            deal consistent with the constraints.  ``result[k, d, c]``
            is 1 iff card ``c`` is in direction ``d``'s hand in world
            ``k``.
        """
        N = num_samples or self.cfg.num_samples

        # Move to numpy for sampling efficiency
        belief = belief_dist.detach().cpu().numpy().astype(np.float64)  # (52, 2)
        vis = visible_cards.detach().cpu().numpy().astype(np.float64)   # (52,)

        played = np.zeros(52, dtype=np.float64)
        if cards_played is not None:
            played = cards_played.detach().cpu().numpy().astype(np.float64)

        # Build base hands from visible information
        base_hands = np.zeros((4, 52), dtype=np.float64)
        for d, h_tensor in visible_hands.items():
            base_hands[d.value] = h_tensor.detach().cpu().numpy().astype(np.float64)

        # Remaining capacity per hand
        remaining = np.array(
            [hand_sizes.get(Direction(i), 0) for i in range(4)], dtype=np.int64
        )
        for d_idx in range(4):
            remaining[d_idx] -= int(base_hands[d_idx].sum())

        # Identify hidden cards: not visible and not played
        hidden_mask = (vis < 0.5) & (played < 0.5)
        hidden_indices = np.where(hidden_mask)[0]  # card indices that need assignment

        # Identify hidden hands (indices into Direction for LHO=0, RHO=1
        # in belief_dist).  By convention (from BeliefNetwork) belief
        # column 0 = LHO, column 1 = RHO.  We need to map these to
        # actual Direction values.  The caller passes hand_sizes
        # keyed by Direction, so we need a mapping.  We use the two
        # directions that have remaining > 0 and are *not* fully visible.
        # For simplicity we assign: hidden_hand_dirs[0] corresponds to
        # belief col 0, hidden_hand_dirs[1] to belief col 1.
        hidden_hand_dirs = []
        for d_idx in range(4):
            if remaining[d_idx] > 0:
                hidden_hand_dirs.append(d_idx)
        # Pad if fewer than 2 (shouldn't happen in normal play, but be safe)
        while len(hidden_hand_dirs) < 2:
            hidden_hand_dirs.append(hidden_hand_dirs[-1] if hidden_hand_dirs else 0)

        results = np.zeros((N, 4, 52), dtype=np.float32)

        for k in range(N):
            world = self._sample_one_world(
                base_hands, remaining.copy(), hidden_indices,
                belief, hidden_hand_dirs,
            )
            results[k] = world

        return torch.from_numpy(results)

    # -----------------------------------------------------------------
    # Single world sampling
    # -----------------------------------------------------------------

    def _sample_one_world(
        self,
        base_hands: np.ndarray,       # (4, 52) starting point
        remaining: np.ndarray,         # (4,) slots left per hand
        hidden_indices: np.ndarray,    # card indices to assign
        belief: np.ndarray,            # (52, 2)
        hidden_dirs: list[int],        # Direction indices for belief cols
    ) -> np.ndarray:
        """Produce one consistent deal by sequential proportional assignment.

        For each hidden card (shuffled), compute the probability of
        placing it in each hidden hand, proportional to:
            p_assign(hand_j) = belief(card, j) * (remaining_j > 0)
        Then sample and update remaining counts.
        """
        hands = base_hands.copy()
        rem = remaining.copy()

        # Shuffle card order for diversity
        order = self._rng.permutation(hidden_indices)

        for c_idx in order:
            # Belief-weighted probability for each hidden hand
            probs = np.zeros(len(hidden_dirs), dtype=np.float64)
            for j, d_idx in enumerate(hidden_dirs):
                if rem[d_idx] > 0:
                    probs[j] = max(belief[c_idx, j], 1e-8)

            total = probs.sum()
            if total < 1e-12:
                # Fallback: uniform over hands with capacity
                for j, d_idx in enumerate(hidden_dirs):
                    if rem[d_idx] > 0:
                        probs[j] = 1.0
                total = probs.sum()
                if total < 1e-12:
                    # No capacity at all -- skip card (shouldn't happen)
                    continue

            probs /= total

            # Sample hand
            j = self._rng.choice(len(hidden_dirs), p=probs)
            d_idx = hidden_dirs[j]

            hands[d_idx, c_idx] = 1.0
            rem[d_idx] -= 1

        return hands

    # -----------------------------------------------------------------
    # Batch-friendly: tensor version
    # -----------------------------------------------------------------

    @torch.no_grad()
    def sample_worlds_from_belief_net(
        self,
        belief_net: torch.nn.Module,
        visible_cards: torch.Tensor,
        play_sequence: torch.Tensor,
        auction_summary: torch.Tensor,
        contract_info: torch.Tensor,
        hand_sizes: dict[Direction, int],
        visible_hands: dict[Direction, torch.Tensor],
        cards_played: torch.Tensor | None = None,
        num_samples: int | None = None,
    ) -> torch.Tensor:
        """End-to-end: run belief net, then sample.

        Convenience wrapper that first runs the belief network to get
        the distribution, applies sigmoid, then calls
        ``sample_worlds``.
        """
        belief_net.eval()
        device = visible_cards.device

        logits = belief_net(
            visible_cards.unsqueeze(0).to(device),
            play_sequence.unsqueeze(0).to(device),
            auction_summary.unsqueeze(0).to(device),
            contract_info.unsqueeze(0).to(device),
        )  # (1, 52, 2)

        belief_dist = torch.sigmoid(logits.squeeze(0))  # (52, 2)

        return self.sample_worlds(
            belief_dist=belief_dist,
            visible_cards=visible_cards,
            hand_sizes=hand_sizes,
            visible_hands=visible_hands,
            cards_played=cards_played,
            num_samples=num_samples,
        )


# ---------------------------------------------------------------------------
# Validation utility
# ---------------------------------------------------------------------------

def validate_worlds(
    worlds: torch.Tensor,
    hand_sizes: dict[Direction, int],
    cards_played: torch.Tensor | None = None,
) -> bool:
    """Check that sampled worlds are valid deals.

    Verifies:
      - Each card appears in exactly one hand (or is played).
      - Each hand has the expected number of cards.

    Returns True if all worlds pass validation.
    """
    N = worlds.size(0)
    total_cards_in_play = sum(hand_sizes.values())

    for k in range(N):
        w = worlds[k]  # (4, 52)

        # Check per-card: each card assigned to at most one hand
        card_counts = w.sum(dim=0)  # (52,)
        if cards_played is not None:
            card_counts = card_counts + cards_played
        # Cards should be assigned exactly once (or be played)
        if (card_counts > 1.01).any():
            logger.warning("World %d: card assigned to multiple hands", k)
            return False

        # Check hand sizes
        for d in Direction:
            expected = hand_sizes.get(d, 0)
            actual = int(w[d.value].sum().item())
            if actual != expected:
                logger.warning(
                    "World %d: %s has %d cards, expected %d",
                    k, d.name, actual, expected,
                )
                return False

    return True
