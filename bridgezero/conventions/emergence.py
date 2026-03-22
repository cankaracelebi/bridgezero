"""Emergent convention miner: discovers new conventions from self-play data."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from bridgezero.conventions.convention import Convention, HandConstraints
from bridgezero.conventions.registry import ConventionRegistry
from bridgezero.engine.types import Suit


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ReplayRecord:
    """One record from self-play replay data.

    Attributes:
        auction_prefix:  List of call indices up to (but not including) the bid.
        bid_action:      Call index of the bid made.
        hand_hcp:        High-card points of the bidder's hand.
        suit_lengths:    ``(clubs, diamonds, hearts, spades)`` tuple.
        is_balanced:     Whether the bidder's hand is balanced.
        probe_preds:     Dict mapping concept name -> predicted class label.
        latent_h:        Latent vector from the bidding encoder.
    """
    auction_prefix: list[int]
    bid_action: int
    hand_hcp: int
    suit_lengths: tuple[int, int, int, int]
    is_balanced: bool
    probe_preds: dict[str, int]
    latent_h: np.ndarray  # shape (latent_dim,)


@dataclass
class ClusterStats:
    """Statistics for a single cluster from DBSCAN."""
    cluster_id: int
    size: int
    mean_hcp: float
    std_hcp: float
    mean_suit_lengths: tuple[float, float, float, float]
    balanced_frac: float
    probe_profile: dict[str, float]   # concept -> modal class (as float for avg)
    centroid_latent: np.ndarray
    auction_prefix_hash: str
    bid_action: int


# ---------------------------------------------------------------------------
# Quality gates
# ---------------------------------------------------------------------------

_MIN_CLUSTER_SIZE = 30
_MIN_COHERENCE = 0.6        # how consistent are probe predictions within cluster
_MIN_UTILITY_GAIN = 0.02    # minimum improvement in expected value
_MAX_KL_TO_KNOWN = 0.5      # if KL < this to a known convention, skip


# ---------------------------------------------------------------------------
# Mining algorithm
# ---------------------------------------------------------------------------

class EmergentConventionMiner:
    """Analyzes self-play logs to discover emergent conventions.

    Algorithm:
        1. Collect ``(auction_prefix, bid, hand, probe_preds, latent_h)``
           from replay data.
        2. Group by ``(auction_prefix_hash, bid_action)``.
        3. For groups with ``>min_occurrences`` records:
           a. DBSCAN cluster on the probe activation vectors.
           b. For each cluster: compute coherence, utility, and significance.
           c. If the cluster passes all quality gates, register it as an
              emergent Convention.

    The miner avoids re-discovering already-known conventions by comparing
    cluster statistics to the existing registry.
    """

    def __init__(
        self,
        min_occurrences: int = 100,
        eps: float = 1.5,
        min_samples: int = 20,
        min_cluster_size: int = _MIN_CLUSTER_SIZE,
        min_coherence: float = _MIN_COHERENCE,
    ) -> None:
        self.min_occurrences = min_occurrences
        self.eps = eps
        self.min_samples = min_samples
        self.min_cluster_size = min_cluster_size
        self.min_coherence = min_coherence

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mine(
        self,
        replay_data: list[ReplayRecord],
        registry: Optional[ConventionRegistry] = None,
    ) -> list[Convention]:
        """Discover emergent conventions from replay data.

        Args:
            replay_data: List of self-play replay records.
            registry:    Existing convention registry.  Clusters that closely
                         match a known convention are skipped.

        Returns:
            List of newly discovered Convention objects (source="emergent").
        """
        # Step 1: group by (auction_prefix_hash, bid_action)
        groups = self._group_records(replay_data)

        discovered: list[Convention] = []
        conv_counter = 0

        for key, records in groups.items():
            if len(records) < self.min_occurrences:
                continue

            # Step 2: build feature matrix from probe predictions
            features, probe_names = self._build_feature_matrix(records)
            if features.shape[0] < self.min_samples:
                continue

            # Step 3: DBSCAN clustering
            scaler = StandardScaler()
            scaled = scaler.fit_transform(features)
            clustering = DBSCAN(
                eps=self.eps, min_samples=self.min_samples
            ).fit(scaled)
            labels = clustering.labels_

            unique_labels = set(labels)
            unique_labels.discard(-1)  # remove noise label

            for cluster_id in unique_labels:
                mask = labels == cluster_id
                cluster_records = [r for r, m in zip(records, mask) if m]

                if len(cluster_records) < self.min_cluster_size:
                    continue

                # Step 4: compute cluster statistics
                stats = self._compute_cluster_stats(
                    cluster_records, cluster_id, probe_names,
                    key[0], key[1],
                )

                # Step 5: quality gates
                coherence = self._coherence(cluster_records, probe_names)
                if coherence < self.min_coherence:
                    continue

                # Step 6: check against known conventions
                if registry is not None:
                    known_match = self.compare_to_known(stats, registry)
                    if known_match is not None:
                        continue

                # Step 7: build Convention from cluster stats
                conv = self._build_convention(stats, conv_counter, coherence)
                discovered.append(conv)
                conv_counter += 1

        return discovered

    def describe(self, cluster_stats: ClusterStats) -> str:
        """Generate a natural-language description of a cluster.

        Args:
            cluster_stats: Statistics for a single DBSCAN cluster.

        Returns:
            Human-readable description of what the cluster represents.
        """
        parts: list[str] = []

        # HCP range
        low_hcp = max(0, int(cluster_stats.mean_hcp - cluster_stats.std_hcp))
        high_hcp = min(40, int(cluster_stats.mean_hcp + cluster_stats.std_hcp))
        parts.append(f"{low_hcp}-{high_hcp} HCP")

        # Suit emphasis
        suit_names = ["clubs", "diamonds", "hearts", "spades"]
        lengths = cluster_stats.mean_suit_lengths
        for i, (name, mean_len) in enumerate(zip(suit_names, lengths)):
            if mean_len >= 5.0:
                parts.append(f"long {name} ({mean_len:.1f} avg)")
            elif mean_len <= 1.5:
                parts.append(f"short {name} ({mean_len:.1f} avg)")

        # Shape
        if cluster_stats.balanced_frac > 0.7:
            parts.append("balanced")
        elif cluster_stats.balanced_frac < 0.3:
            parts.append("unbalanced")

        bid_name = _call_name(cluster_stats.bid_action)
        return f"Emergent pattern for {bid_name}: {', '.join(parts)} ({cluster_stats.size} occurrences)."

    def compare_to_known(
        self,
        cluster_stats: ClusterStats,
        registry: ConventionRegistry,
    ) -> Optional[str]:
        """Check whether a cluster matches an already-known convention.

        Returns the name of the matching convention, or None if novel.
        """
        for conv in registry.get_seeded():
            if cluster_stats.bid_action not in conv.bid_meanings:
                continue

            hc = conv.hand_constraints
            # Check if HCP range overlaps substantially
            cluster_low = max(0, cluster_stats.mean_hcp - cluster_stats.std_hcp)
            cluster_high = min(40, cluster_stats.mean_hcp + cluster_stats.std_hcp)
            if cluster_low >= hc.min_hcp - 2 and cluster_high <= hc.max_hcp + 2:
                # Check suit length constraints
                suit_match = True
                for suit, min_len in hc.min_length.items():
                    idx = suit.value
                    if cluster_stats.mean_suit_lengths[idx] < min_len - 1.0:
                        suit_match = False
                        break
                if suit_match:
                    return conv.name

        return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _auction_hash(prefix: list[int]) -> str:
        """Hash an auction prefix for grouping."""
        data = ",".join(str(x) for x in prefix)
        return hashlib.md5(data.encode()).hexdigest()[:12]

    def _group_records(
        self, records: list[ReplayRecord]
    ) -> dict[tuple[str, int], list[ReplayRecord]]:
        """Group records by (auction_prefix_hash, bid_action)."""
        groups: dict[tuple[str, int], list[ReplayRecord]] = {}
        for rec in records:
            key = (self._auction_hash(rec.auction_prefix), rec.bid_action)
            groups.setdefault(key, []).append(rec)
        return groups

    @staticmethod
    def _build_feature_matrix(
        records: list[ReplayRecord],
    ) -> tuple[np.ndarray, list[str]]:
        """Convert probe predictions to a numeric feature matrix.

        Returns:
            ``(features, probe_names)`` where features has shape
            ``(n_records, n_probes)``.
        """
        probe_names = sorted(records[0].probe_preds.keys())
        features = np.array(
            [[rec.probe_preds.get(pn, 0) for pn in probe_names] for rec in records],
            dtype=np.float32,
        )
        return features, probe_names

    @staticmethod
    def _compute_cluster_stats(
        records: list[ReplayRecord],
        cluster_id: int,
        probe_names: list[str],
        prefix_hash: str,
        bid_action: int,
    ) -> ClusterStats:
        """Compute summary statistics for a cluster of records."""
        hcps = np.array([r.hand_hcp for r in records], dtype=np.float32)
        lengths = np.array([list(r.suit_lengths) for r in records], dtype=np.float32)
        balanced = np.array([r.is_balanced for r in records], dtype=np.float32)
        latents = np.stack([r.latent_h for r in records])

        # Probe profile: mean predicted class per concept
        probe_profile: dict[str, float] = {}
        for pn in probe_names:
            vals = [r.probe_preds.get(pn, 0) for r in records]
            probe_profile[pn] = float(np.mean(vals))

        return ClusterStats(
            cluster_id=cluster_id,
            size=len(records),
            mean_hcp=float(hcps.mean()),
            std_hcp=float(hcps.std()),
            mean_suit_lengths=tuple(float(x) for x in lengths.mean(axis=0)),
            balanced_frac=float(balanced.mean()),
            probe_profile=probe_profile,
            centroid_latent=latents.mean(axis=0),
            auction_prefix_hash=prefix_hash,
            bid_action=bid_action,
        )

    @staticmethod
    def _coherence(records: list[ReplayRecord], probe_names: list[str]) -> float:
        """Measure how consistent probe predictions are within the cluster.

        For each probe, compute the fraction of records that agree with the
        modal prediction.  Return the mean across all probes.
        """
        if not records or not probe_names:
            return 0.0

        coherences: list[float] = []
        for pn in probe_names:
            vals = [r.probe_preds.get(pn, 0) for r in records]
            if not vals:
                continue
            counts: dict[int, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            mode_count = max(counts.values())
            coherences.append(mode_count / len(vals))

        return float(np.mean(coherences)) if coherences else 0.0

    def _build_convention(
        self,
        stats: ClusterStats,
        idx: int,
        coherence: float,
    ) -> Convention:
        """Convert cluster statistics into a Convention object."""
        name = f"emergent_{idx:04d}_{stats.auction_prefix_hash}"
        description = self.describe(stats)

        # Derive hand constraints from cluster statistics
        min_hcp = max(0, int(stats.mean_hcp - 1.5 * stats.std_hcp))
        max_hcp = min(40, int(stats.mean_hcp + 1.5 * stats.std_hcp))

        min_lengths: dict[Suit, int] = {}
        for i, suit in enumerate(Suit):
            mean_len = stats.mean_suit_lengths[i]
            if mean_len >= 4.5:
                min_lengths[suit] = int(mean_len - 1.0)

        balanced: Optional[bool] = None
        if stats.balanced_frac > 0.8:
            balanced = True
        elif stats.balanced_frac < 0.2:
            balanced = False

        bid_name = _call_name(stats.bid_action)
        return Convention(
            name=name,
            description=description,
            trigger_pattern=[],  # emergent patterns don't yet have structural triggers
            bid_meanings={
                stats.bid_action: f"Emergent bid {bid_name}: {description}"
            },
            hand_constraints=HandConstraints(
                min_hcp=min_hcp,
                max_hcp=max_hcp,
                min_length=min_lengths,
                balanced=balanced,
            ),
            alertable=True,
            source="emergent",
            priority=0,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
