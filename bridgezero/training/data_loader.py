"""Data loading for supervised pre-training.

Handles:
- Synthetic deal generation (deal random hands, compute DDS, extract expert bids)
- Batching with proper padding for variable-length auctions
- Train/val split
- Concept label extraction for probe supervision

When PBN files are unavailable, the SyntheticBiddingGenerator creates training
data from random deals using the RuleAgent as a teacher.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from bridgezero.engine.types import (
    Call,
    Card,
    Contract,
    Deal,
    Direction,
    Hand,
    Strain,
    Suit,
    Vulnerability,
    NUM_CALLS,
    PASS,
)
from bridgezero.engine.auction import Auction
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GameResult
from bridgezero.engine.trick import PlayState
from bridgezero.engine.scoring import normalize_score
from bridgezero.engine.state import (
    encode_bidding_observation,
    encode_play_observation,
    encode_hand,
    encode_vulnerability,
    BIDDING_OBS_DIM,
    PLAY_OBS_DIM,
)
from bridgezero.cardplay.encoder import encode_full_deal, FULL_DEAL_DIM

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Concept label extraction (for probe supervision)
# ---------------------------------------------------------------------------

NUM_CONCEPTS = 60


def extract_concept_labels(hand: Hand, direction: Direction, auction: Auction) -> np.ndarray:
    """Extract ground-truth concept labels from a hand for probe supervision.

    Returns a float32 vector of length NUM_CONCEPTS.  Concepts are bucketed
    into categories:

    Indices  0-3  : HCP bucket (0-9, 10-12, 13-15, 16+)  one-hot
    Indices  4-7  : Spade length bucket (0-2, 3, 4, 5+)   one-hot
    Indices  8-11 : Heart length bucket  (same)
    Indices 12-15 : Diamond length bucket (same)
    Indices 16-19 : Club length bucket    (same)
    Index   20    : Is balanced (float 0/1)
    Index   21    : Has void (float 0/1)
    Index   22    : Has singleton (float 0/1)
    Index   23    : Has 6+ card suit (float 0/1)
    Index   24    : Has 7+ card suit (float 0/1)
    Indices 25-28 : Number of aces (0, 1, 2, 3+) one-hot
    Indices 29-32 : Number of kings (0, 1, 2, 3+) one-hot
    Index   33    : Has major fit (partner opened a major and we have 3+ support)
    Index   34    : HCP raw / 37.0  (continuous, for regression probes)
    Indices 35-38 : Suit lengths raw / 13.0  (S, H, D, C continuous)
    Index   39    : Total points (HCP + distribution) / 40.0
    Index   40    : Opening bid available
    Indices 41-44 : Longest suit indicator (one-hot S, H, D, C)
    Indices 45-48 : Shortest suit indicator (one-hot S, H, D, C)
    Index   49    : Number of stoppers / 4.0 (suits with A/K/Qx+)
    Indices 50-59 : Reserved (zero) for convention-specific probes added later
    """
    labels = np.zeros(NUM_CONCEPTS, dtype=np.float32)

    hcp = hand.hcp()
    dist = hand.distribution()  # (S, H, D, C)

    # HCP bucket (0-3)
    if hcp <= 9:
        labels[0] = 1.0
    elif hcp <= 12:
        labels[1] = 1.0
    elif hcp <= 15:
        labels[2] = 1.0
    else:
        labels[3] = 1.0

    # Suit length buckets (4-19)
    for i, length in enumerate(dist):
        base = 4 + i * 4
        if length <= 2:
            labels[base] = 1.0
        elif length == 3:
            labels[base + 1] = 1.0
        elif length == 4:
            labels[base + 2] = 1.0
        else:
            labels[base + 3] = 1.0

    # Shape features (20-24)
    labels[20] = float(hand.is_balanced())
    labels[21] = float(any(d == 0 for d in dist))
    labels[22] = float(any(d == 1 for d in dist))
    labels[23] = float(any(d >= 6 for d in dist))
    labels[24] = float(any(d >= 7 for d in dist))

    # Honor counts (25-32)
    from bridgezero.engine.types import Rank
    aces = sum(1 for c in hand if c.rank == Rank.ACE)
    kings = sum(1 for c in hand if c.rank == Rank.KING)
    labels[25 + min(aces, 3)] = 1.0
    labels[29 + min(kings, 3)] = 1.0

    # Major fit with partner (33) -- simplified: check if auction suggests it
    # (This is approximate; refined during actual play)
    labels[33] = 0.0  # default; can be refined with auction context

    # Continuous features
    labels[34] = hcp / 37.0
    for i, length in enumerate(dist):
        labels[35 + i] = length / 13.0

    # Distribution points: void=3, singleton=2, doubleton=1
    dist_pts = sum(3 if d == 0 else 2 if d == 1 else 1 if d == 2 else 0 for d in dist)
    labels[39] = (hcp + dist_pts) / 40.0

    # Opening bid available (40)
    labels[40] = float(hcp >= 12)

    # Longest suit indicator (41-44)
    longest_idx = max(range(4), key=lambda i: (dist[i], i))
    labels[41 + longest_idx] = 1.0

    # Shortest suit indicator (45-48)
    shortest_idx = min(range(4), key=lambda i: (dist[i], -i))
    labels[45 + shortest_idx] = 1.0

    # Stoppers (49): count suits with A, K, or Q with at least doubleton support
    stoppers = 0
    for suit in Suit:
        cards_in_suit = hand.cards_in_suit(suit)
        length = len(cards_in_suit)
        if length == 0:
            continue
        ranks = [c.rank for c in cards_in_suit]
        if Rank.ACE in ranks:
            stoppers += 1
        elif Rank.KING in ranks and length >= 2:
            stoppers += 1
        elif Rank.QUEEN in ranks and length >= 3:
            stoppers += 1
    labels[49] = stoppers / 4.0

    # 50-59 reserved
    return labels


# ---------------------------------------------------------------------------
# Bidding Dataset
# ---------------------------------------------------------------------------

@dataclass
class BiddingSample:
    """Single bidding training sample."""
    hand: np.ndarray         # [52] float32 binary
    obs: np.ndarray          # [BIDDING_OBS_DIM] float32
    legal_mask: np.ndarray   # [NUM_CALLS] bool
    target_bid: int          # call index 0-37
    vulnerability: np.ndarray  # [4] float32
    concept_labels: np.ndarray  # [NUM_CONCEPTS] float32
    value_target: float      # normalized score [-1, 1]


class BiddingDataset(Dataset):
    """Dataset of bidding decisions for supervised training.

    Each sample provides:
    - obs: full bidding observation vector
    - legal_mask: which calls are legal
    - target_bid: index of the expert's bid
    - concept_labels: ground-truth concept labels for probes
    - value_target: normalized game score for value head
    """

    def __init__(self, samples: list[BiddingSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "obs": torch.as_tensor(s.obs, dtype=torch.float32),
            "legal_mask": torch.as_tensor(s.legal_mask, dtype=torch.bool),
            "target_bid": torch.tensor(s.target_bid, dtype=torch.long),
            "concept_labels": torch.as_tensor(s.concept_labels, dtype=torch.float32),
            "value_target": torch.tensor(s.value_target, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Card Play Dataset
# ---------------------------------------------------------------------------

@dataclass
class CardPlaySample:
    """Single card play training sample."""
    obs: np.ndarray        # [PLAY_OBS_DIM] float32
    legal_mask: np.ndarray  # [52] bool
    target_card: int       # card index 0-51
    is_declarer: bool
    tricks_target: float   # normalized declarer tricks / 13


class CardPlayDataset(Dataset):
    """Dataset of card play decisions for supervised training.

    Each sample provides:
    - obs: play observation vector (752 dims)
    - legal_mask: which cards are legal
    - target_card: index of the expert's card
    - tricks_target: normalized target for value head
    - is_declarer: whether this is a declarer-side decision
    """

    def __init__(self, samples: list[CardPlaySample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "obs": torch.as_tensor(s.obs, dtype=torch.float32),
            "legal_mask": torch.as_tensor(s.legal_mask, dtype=torch.bool),
            "target_card": torch.tensor(s.target_card, dtype=torch.long),
            "is_declarer": torch.tensor(s.is_declarer, dtype=torch.bool),
            "tricks_target": torch.tensor(s.tricks_target, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Trick Estimator Dataset
# ---------------------------------------------------------------------------

@dataclass
class TrickEstimatorSample:
    """Single trick estimator training sample."""
    deal_tensor: np.ndarray   # [FULL_DEAL_DIM] float32
    dds_tricks: float         # normalized tricks / 13


class TrickEstimatorDataset(Dataset):
    """Dataset of (deal, DDS tricks) pairs for trick estimator training.

    Each sample provides:
    - deal_tensor: full deal encoding (222 dims)
    - dds_tricks: target trick count (normalized by / 13)
    """

    def __init__(self, samples: list[TrickEstimatorSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "deal_tensor": torch.as_tensor(s.deal_tensor, dtype=torch.float32),
            "dds_tricks": torch.tensor(s.dds_tricks, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Synthetic Data Generator
# ---------------------------------------------------------------------------

class SyntheticBiddingGenerator:
    """Generate bidding training data from random deals + RuleAgent.

    Used as a bootstrap data source when PBN/human data is unavailable.
    The RuleAgent provides reasonable-quality bid labels for initial
    supervised pre-training.
    """

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)

    def generate_bidding_samples(
        self,
        num_deals: int,
        *,
        dds_values: Optional[dict[int, dict[tuple, int]]] = None,
    ) -> list[BiddingSample]:
        """Generate bidding samples from random deals played by RuleAgent.

        Parameters
        ----------
        num_deals : int
            Number of random deals to generate.
        dds_values : dict, optional
            Pre-computed DDS values keyed by deal index.  If None, a fixed
            value_target of 0.0 is used for all samples.

        Returns
        -------
        List of BiddingSample instances.
        """
        from bridgezero.agents.rule_agent import RuleAgent

        agent = RuleAgent(seed=self.rng.randint(0, 2**31))
        agents = {d: agent for d in Direction}
        samples: list[BiddingSample] = []

        vulnerabilities = list(Vulnerability)

        for deal_idx in range(num_deals):
            dealer = Direction(deal_idx % 4)
            vul = vulnerabilities[deal_idx % 4]
            deal = deal_random(dealer=dealer, vulnerability=vul, rng=self.rng)
            game = Game(deal)

            # Run auction, collecting decisions
            auction_decisions: list[tuple[Direction, Auction, Call]] = []
            while game.phase.value == "bidding":
                player = game.current_player
                # Snapshot the auction before the call
                auction_snapshot = Auction(
                    dealer=game.auction.dealer,
                    calls=list(game.auction.calls),
                )
                call = agent.select_bid(
                    hand_idx=player.value,
                    auction=game.auction,
                    deal=deal,
                )
                auction_decisions.append((player, auction_snapshot, call))
                game.make_call(call)

            # Run card play to get game result for value targets
            if game.phase.value == "playing":
                while game.phase.value == "playing":
                    card = agent.select_card(
                        play_state=game.play_state,
                        deal=deal,
                    )
                    game.play_card(card)

            result = game.result()
            value_target = result.normalized_reward_ns

            # Compute per-direction value targets
            # NS gets the normalized score, EW gets the negated score
            for player, auction_snap, call in auction_decisions:
                hand = deal.hands[player]
                obs = encode_bidding_observation(hand, auction_snap, vul, player)
                legal_mask = np.array(auction_snap.legal_call_mask(), dtype=np.bool_)
                concept_labels = extract_concept_labels(hand, player, auction_snap)

                # Value from this player's perspective
                if player.pair.value == 0:  # NS
                    player_value = value_target
                else:
                    player_value = -value_target

                samples.append(BiddingSample(
                    hand=np.array(hand.to_binary(), dtype=np.float32),
                    obs=obs,
                    legal_mask=legal_mask,
                    target_bid=call.index,
                    vulnerability=np.array([
                        float(vul.is_vulnerable(player.pair)),
                        float(vul.is_vulnerable(player.pair.other)),
                        float(vul.is_vulnerable(player.pair)
                              if player.pair.value == 0
                              else vul.is_vulnerable(player.pair.other)),
                        float(vul.is_vulnerable(player.pair.other)
                              if player.pair.value == 0
                              else vul.is_vulnerable(player.pair)),
                    ], dtype=np.float32),
                    concept_labels=concept_labels,
                    value_target=player_value,
                ))

            if (deal_idx + 1) % 1000 == 0:
                logger.info("Generated %d/%d deals (%d samples)", deal_idx + 1, num_deals, len(samples))

        return samples

    def generate_cardplay_samples(
        self,
        num_deals: int,
    ) -> list[CardPlaySample]:
        """Generate card play samples from random deals played by RuleAgent.

        Parameters
        ----------
        num_deals : int
            Number of random deals to generate.

        Returns
        -------
        List of CardPlaySample instances (for both declarer and defender).
        """
        from bridgezero.agents.rule_agent import RuleAgent

        agent = RuleAgent(seed=self.rng.randint(0, 2**31))
        samples: list[CardPlaySample] = []

        vulnerabilities = list(Vulnerability)

        for deal_idx in range(num_deals):
            dealer = Direction(deal_idx % 4)
            vul = vulnerabilities[deal_idx % 4]
            deal = deal_random(dealer=dealer, vulnerability=vul, rng=self.rng)
            game = Game(deal)

            # Run auction
            while game.phase.value == "bidding":
                player = game.current_player
                call = agent.select_bid(
                    hand_idx=player.value,
                    auction=game.auction,
                    deal=deal,
                )
                game.make_call(call)

            if game.phase.value != "playing":
                continue  # Passed out, no card play data

            auction = Auction(
                dealer=game.auction.dealer,
                calls=list(game.auction.calls),
            )
            contract = game.play_state.contract
            declarer = contract.declarer
            dummy = declarer.partner

            # Play cards, collecting decisions
            play_decisions: list[tuple[Direction, np.ndarray, np.ndarray, int, bool]] = []
            while game.phase.value == "playing":
                player = game.play_state.current_player
                acting = game.play_state.acting_player

                # Encode observation from the acting player's perspective
                obs = encode_play_observation(game.play_state, acting, auction, vul)
                legal = game.play_state.legal_cards()
                legal_mask = np.zeros(52, dtype=np.bool_)
                for c in legal:
                    legal_mask[c.index] = True

                card = agent.select_card(play_state=game.play_state, deal=deal)
                is_decl = acting in (declarer, dummy)
                play_decisions.append((acting, obs, legal_mask, card.index, is_decl))
                game.play_card(card)

            # Compute final trick count for value targets
            result = game.result()
            declarer_tricks = result.declarer_tricks

            for acting, obs, legal_mask, card_idx, is_decl in play_decisions:
                tricks_target = declarer_tricks / 13.0

                samples.append(CardPlaySample(
                    obs=obs,
                    legal_mask=legal_mask,
                    target_card=card_idx,
                    is_declarer=is_decl,
                    tricks_target=tricks_target,
                ))

            if (deal_idx + 1) % 1000 == 0:
                logger.info(
                    "Generated %d/%d card play deals (%d samples)",
                    deal_idx + 1, num_deals, len(samples),
                )

        return samples

    def generate_trick_estimator_samples(
        self,
        num_deals: int,
        dds_solve_fn=None,
    ) -> list[TrickEstimatorSample]:
        """Generate trick estimator training data.

        If ``dds_solve_fn`` is provided (callable that takes a Deal and returns
        dict[(Strain, Direction), int]), uses DDS results.  Otherwise falls back
        to RuleAgent play results as noisy labels.

        Parameters
        ----------
        num_deals : int
            Number of random deals.
        dds_solve_fn : callable, optional
            Function with signature ``(Deal) -> dict[(Strain, Direction), int]``.
            If None, uses simulated play results as approximate labels.

        Returns
        -------
        List of TrickEstimatorSample.
        """
        from bridgezero.agents.rule_agent import RuleAgent

        agent = RuleAgent(seed=self.rng.randint(0, 2**31))
        samples: list[TrickEstimatorSample] = []

        vulnerabilities = list(Vulnerability)
        strains = list(Strain)

        for deal_idx in range(num_deals):
            dealer = Direction(deal_idx % 4)
            vul = vulnerabilities[deal_idx % 4]
            deal = deal_random(dealer=dealer, vulnerability=vul, rng=self.rng)

            if dds_solve_fn is not None:
                # Use DDS for all strain/declarer combinations
                try:
                    dd_table = dds_solve_fn(deal)
                except Exception:
                    logger.warning("DDS failed for deal %d, skipping", deal_idx)
                    continue

                for strain in strains:
                    for direction in Direction:
                        tricks = dd_table.get((strain, direction), 0)
                        # Create a synthetic contract for encoding
                        contract = Contract(
                            level=1,  # level doesn't matter for trick estimator
                            strain=strain,
                            declarer=direction,
                        )
                        deal_tensor = encode_full_deal(
                            deal.hands, contract, vul,
                        ).numpy()
                        samples.append(TrickEstimatorSample(
                            deal_tensor=deal_tensor,
                            dds_tricks=tricks / 13.0,
                        ))
            else:
                # Fallback: play with RuleAgent and use result as noisy label
                # Pick a random strain and declarer
                strain = strains[self.rng.randint(0, 4)]
                direction = Direction(self.rng.randint(0, 3))
                contract = Contract(level=1, strain=strain, declarer=direction)

                # We can't easily simulate play for arbitrary contracts without
                # a proper auction, so use deal + contract encoding with a
                # heuristic trick estimate based on HCP
                hand = deal.hands[direction]
                partner_hand = deal.hands[direction.partner]
                combined_hcp = hand.hcp() + partner_hand.hcp()
                # Rough estimate: 6 + (combined_hcp - 20) / 3, clipped to [0, 13]
                est_tricks = max(0.0, min(13.0, 6.0 + (combined_hcp - 20) / 3.0))
                # Add noise
                est_tricks += self._np_rng.normal(0, 0.5)
                est_tricks = max(0.0, min(13.0, est_tricks))

                deal_tensor = encode_full_deal(
                    deal.hands, contract, vul,
                ).numpy()
                samples.append(TrickEstimatorSample(
                    deal_tensor=deal_tensor,
                    dds_tricks=est_tricks / 13.0,
                ))

            if (deal_idx + 1) % 1000 == 0:
                logger.info(
                    "Generated %d/%d trick est deals (%d samples)",
                    deal_idx + 1, num_deals, len(samples),
                )

        return samples


# ---------------------------------------------------------------------------
# Data loading utilities
# ---------------------------------------------------------------------------

def create_bidding_dataloaders(
    samples: list[BiddingSample],
    batch_size: int = 1024,
    val_fraction: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Split samples into train/val and create DataLoaders.

    Returns
    -------
    (train_loader, val_loader) tuple.
    """
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    val_size = int(len(samples) * val_fraction)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_samples = [samples[i] for i in train_indices]
    val_samples = [samples[i] for i in val_indices]

    train_ds = BiddingDataset(train_samples)
    val_ds = BiddingDataset(val_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


def create_cardplay_dataloaders(
    samples: list[CardPlaySample],
    batch_size: int = 2048,
    val_fraction: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Split card play samples and create DataLoaders."""
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    val_size = int(len(samples) * val_fraction)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_ds = CardPlayDataset([samples[i] for i in train_indices])
    val_ds = CardPlayDataset([samples[i] for i in val_indices])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


def create_trick_estimator_dataloaders(
    samples: list[TrickEstimatorSample],
    batch_size: int = 4096,
    val_fraction: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Split trick estimator samples and create DataLoaders."""
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    val_size = int(len(samples) * val_fraction)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_ds = TrickEstimatorDataset([samples[i] for i in train_indices])
    val_ds = TrickEstimatorDataset([samples[i] for i in val_indices])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


def save_samples(samples: list, path: Path) -> None:
    """Serialize a list of dataclass samples to disk using torch.save."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, path)
    logger.info("Saved %d samples to %s", len(samples), path)


def load_samples(path: Path) -> list:
    """Load serialized samples from disk."""
    samples = torch.load(path, weights_only=False)
    logger.info("Loaded %d samples from %s", len(samples), path)
    return samples
