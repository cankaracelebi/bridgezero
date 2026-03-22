"""Bidding policy: wraps the network with action masking, sampling, and explanation.

``BiddingPolicy`` is the primary interface for both inference and training.
It combines :class:`BiddingNetwork` and :class:`ConceptProbes` behind a clean
API that handles encoding, legal-move masking, temperature-controlled sampling,
and structured concept read-outs.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from bridgezero.engine.types import Call, Direction, Hand, NUM_CALLS
from bridgezero.engine.auction import Auction
from bridgezero.bidding.encoder import BiddingEncoder
from bridgezero.bidding.network import BiddingNetwork
from bridgezero.bidding.probes import ConceptProbes
from bridgezero.bidding.concepts import CONCEPT_DEFS, CONVENTION_NAMES


class BiddingPolicy:
    """Wraps BiddingNetwork + ConceptProbes for inference and training.

    Parameters
    ----------
    network : BiddingNetwork
        The bidding transformer.
    probes : ConceptProbes | None
        Concept probes (optional; used for explanation and auxiliary loss).
    device : torch.device | str
        Device for inference.
    temperature : float
        Sampling temperature (1.0 = standard; <1 = sharper; >1 = more random).
    """

    def __init__(
        self,
        network: BiddingNetwork,
        probes: Optional[ConceptProbes] = None,
        device: torch.device | str = "cpu",
        temperature: float = 1.0,
    ):
        self.network = network
        self.probes = probes
        self.device = torch.device(device)
        self.temperature = temperature
        self.encoder = BiddingEncoder()

        self.network.to(self.device)
        if self.probes is not None:
            self.probes.to(self.device)

    # ------------------------------------------------------------------
    # Inference: select a bid
    # ------------------------------------------------------------------

    @torch.no_grad()
    def select_bid(
        self,
        hand: Hand,
        auction: Auction,
        perspective: Optional[Direction] = None,
        greedy: bool = False,
    ) -> tuple[Call, float, float, dict[str, torch.Tensor] | None]:
        """Choose a bid for the current position.

        Parameters
        ----------
        hand : Hand
            The hand of the player to bid.
        auction : Auction
            Current auction state.
        perspective : Direction | None
            Seat of the bidder.  Defaults to ``auction.current_player``.
        greedy : bool
            If True, always pick the highest-probability legal call.

        Returns
        -------
        call : Call
            The selected call.
        log_prob : float
            Log-probability of the selected call under the policy.
        value : float
            Estimated value from the value head.
        probe_preds : dict[str, Tensor] | None
            Per-concept logit predictions (or None if probes are disabled).
        """
        if perspective is None:
            perspective = auction.current_player

        encoded = self.encoder.encode_single(hand, auction, perspective)
        # Add batch dim and move to device
        batch = {k: v.unsqueeze(0).to(self.device) for k, v in encoded.items()}

        policy_logits, value, latent_h = self.network(**batch)
        # policy_logits: (1, 38), value: (1, 1), latent_h: (1, d)

        # Temperature scaling
        if self.temperature != 1.0:
            policy_logits = policy_logits / self.temperature

        probs = F.softmax(policy_logits, dim=-1)  # (1, 38)
        dist = Categorical(probs=probs.squeeze(0))

        if greedy:
            action_idx = probs.squeeze(0).argmax().item()
        else:
            action_idx = dist.sample().item()

        log_prob = dist.log_prob(torch.tensor(action_idx, device=self.device)).item()
        value_scalar = value.squeeze().item()

        # Probe predictions
        probe_preds = None
        if self.probes is not None:
            probe_preds = self.probes(latent_h)  # stop-gradient applied internally

        call = Call.from_index(action_idx)
        return call, log_prob, value_scalar, probe_preds

    # ------------------------------------------------------------------
    # Training: evaluate a specific action
    # ------------------------------------------------------------------

    def evaluate_bid(
        self,
        hand: torch.Tensor,
        auction_tokens: torch.Tensor,
        auction_positions: torch.Tensor,
        auction_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate a batch of (state, action) pairs for PPO-style training.

        All inputs are batched tensors already on the correct device.

        Parameters
        ----------
        hand : FloatTensor ``(B, 52)``
        auction_tokens : LongTensor ``(B, S)``
        auction_positions : LongTensor ``(B, S)``
        auction_mask : BoolTensor ``(B, S)``
        legal_mask : BoolTensor ``(B, 38)``
        action : LongTensor ``(B,)``
            The call index that was actually taken.

        Returns
        -------
        log_prob : FloatTensor ``(B,)``
            Log-probability of *action* under the current policy.
        value : FloatTensor ``(B, 1)``
            Value estimate.
        entropy : FloatTensor ``(B,)``
            Policy entropy (useful as a regulariser).
        latent_h : FloatTensor ``(B, d_model)``
            Latent vector for probe supervision.
        """
        policy_logits, value, latent_h = self.network(
            hand, auction_tokens, auction_positions, auction_mask, legal_mask,
        )
        # policy_logits: (B, 38) -- already masked with -inf for illegal

        # Stable log-softmax
        log_probs = F.log_softmax(policy_logits, dim=-1)   # (B, 38)
        probs = F.softmax(policy_logits, dim=-1)            # (B, 38)

        # Log-prob of the taken action
        log_prob = log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)  # (B,)

        # Entropy: -sum(p * log p) only over legal actions
        # For numerical stability, ignore -inf positions (probs are already 0 there)
        entropy = -(probs * log_probs).sum(dim=-1)  # (B,)

        return log_prob, value, entropy, latent_h

    # ------------------------------------------------------------------
    # Explanation: structured concept readout
    # ------------------------------------------------------------------

    def get_explanation(
        self,
        probe_preds: dict[str, torch.Tensor],
    ) -> dict[str, object]:
        """Convert raw probe predictions into a human-readable explanation.

        Parameters
        ----------
        probe_preds : dict[str, Tensor]
            Output of ``ConceptProbes.forward()``.  Each value has shape
            ``(1, num_classes)`` (single-sample inference).

        Returns
        -------
        dict
            Structured read-out with keys like ``"hcp_range"``, ``"is_balanced"``,
            ``"convention_id"``, etc.  Values are the argmax class and, where
            meaningful, a human-readable label.
        """
        result: dict[str, object] = {}

        # HCP range labels
        _hcp_labels = ["0-3", "4-7", "8-10", "11-12", "13-15", "16-17", "18-19", "20+"]
        # Suit quality labels
        _quality_labels = ["poor", "fair", "good"]
        # Honor texture labels
        _texture_labels = ["scattered", "tenace", "solid"]
        # Strain labels
        _strain_labels = ["clubs", "diamonds", "hearts", "spades", "notrump"]

        for cdef in CONCEPT_DEFS:
            if cdef.name not in probe_preds:
                continue
            logits = probe_preds[cdef.name]
            if logits.dim() > 1:
                logits = logits.squeeze(0)
            probs = F.softmax(logits, dim=-1)
            pred_class = probs.argmax().item()
            confidence = probs[pred_class].item()

            # Attach human-readable labels where available
            label: object = pred_class
            if cdef.name == "hcp_range" or cdef.name == "total_points" or cdef.name == "distribution_points":
                if pred_class < len(_hcp_labels):
                    label = _hcp_labels[pred_class]
            elif cdef.name.endswith("_quality"):
                if pred_class < len(_quality_labels):
                    label = _quality_labels[pred_class]
            elif cdef.name.endswith("_honor_texture"):
                if pred_class < len(_texture_labels):
                    label = _texture_labels[pred_class]
            elif cdef.name == "convention_id":
                if pred_class < len(CONVENTION_NAMES):
                    label = CONVENTION_NAMES[pred_class]
            elif cdef.name == "preferred_strain":
                if pred_class < len(_strain_labels):
                    label = _strain_labels[pred_class]
            elif cdef.num_classes == 2:
                label = bool(pred_class)
            elif cdef.name == "longest_suit":
                suit_names = ["clubs", "diamonds", "hearts", "spades"]
                if pred_class < len(suit_names):
                    label = suit_names[pred_class]

            result[cdef.name] = {
                "class": pred_class,
                "label": label,
                "confidence": round(confidence, 3),
            }

        return result

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def train_mode(self) -> None:
        """Set both network and probes to training mode."""
        self.network.train()
        if self.probes is not None:
            self.probes.train()

    def eval_mode(self) -> None:
        """Set both network and probes to evaluation mode."""
        self.network.eval()
        if self.probes is not None:
            self.probes.eval()

    def to(self, device: torch.device | str) -> BiddingPolicy:
        """Move all modules to *device*."""
        self.device = torch.device(device)
        self.network.to(self.device)
        if self.probes is not None:
            self.probes.to(self.device)
        return self

    def save(self, path: str) -> None:
        """Save network and probe weights to a single checkpoint file."""
        state = {"network": self.network.state_dict()}
        if self.probes is not None:
            state["probes"] = self.probes.state_dict()
        torch.save(state, path)

    def load(self, path: str, strict: bool = True) -> None:
        """Load network and probe weights from a checkpoint file."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.network.load_state_dict(state["network"], strict=strict)
        if self.probes is not None and "probes" in state:
            self.probes.load_state_dict(state["probes"], strict=strict)
