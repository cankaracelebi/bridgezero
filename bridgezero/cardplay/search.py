"""Belief-state PIMC search for card play decisions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import numpy as np

from bridgezero.engine.types import Card, Direction, Hand, Strain, Vulnerability
from bridgezero.engine.trick import PlayState
from bridgezero.engine.auction import Auction
from bridgezero.engine.state import encode_play_observation, encode_auction_flat
from bridgezero.cardplay.belief_net import BeliefNetwork
from bridgezero.cardplay.pimc import PIMCSampler, PIMCConfig
from bridgezero.cardplay.encoder import FULL_DEAL_DIM

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trick estimator protocol
# ---------------------------------------------------------------------------

class TrickEstimator(Protocol):
    """Any module that predicts remaining tricks from a full deal + context."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, input_dim) -- full deal encoding + contract info.

        Returns:
            (B, 1) or (B,) -- estimated tricks for declarer.
        """
        ...


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SearchConfig:
    num_worlds: int = 100
    temperature: float = 0.0   # 0 = argmax, >0 = softmax sampling
    use_trick_estimator: bool = True  # False = use simple heuristic


# ---------------------------------------------------------------------------
# Belief-State PIMC Search
# ---------------------------------------------------------------------------

class BeliefStateSearch:
    """Card play decision via belief-sampling and trick estimation.

    Algorithm for each card decision:
        1. Get belief distribution from the belief network.
        2. Sample N consistent worlds from PIMC.
        3. For each legal card:
            - Modify each of the N worlds by playing that card.
            - Batch all (num_legal * N) positions through trick_estimator.
            - Average estimated tricks.
        4. Select the card with the highest average estimated tricks.

    GPU optimisation: all ``num_legal * num_worlds`` forward passes are
    batched into a single GPU kernel to avoid Python-loop overhead.
    """

    def __init__(
        self,
        belief_net: BeliefNetwork,
        trick_estimator: nn.Module,
        config: SearchConfig | None = None,
        pimc_config: PIMCConfig | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.belief_net = belief_net
        self.trick_estimator = trick_estimator
        self.cfg = config or SearchConfig()
        self.sampler = PIMCSampler(pimc_config or PIMCConfig(num_samples=self.cfg.num_worlds))
        self.device = torch.device(device)

        self.belief_net.to(self.device).eval()
        self.trick_estimator.to(self.device).eval()

    # -----------------------------------------------------------------
    # Main search
    # -----------------------------------------------------------------

    @torch.no_grad()
    def select_card(
        self,
        play_state: PlayState,
        viewer: Direction,
        auction: Auction,
        vulnerability_vec: np.ndarray | None = None,
    ) -> Card:
        """Select the best card to play via PIMC search.

        Args:
            play_state: current card-play state.
            viewer: the seat whose turn it is (the acting player).
            auction: the auction (needed for belief-net input).
            vulnerability_vec: optional pre-encoded vulnerability.

        Returns:
            The selected ``Card``.
        """
        legal_cards = play_state.legal_cards()
        if len(legal_cards) == 1:
            return legal_cards[0]

        # 1. Encode and run belief net
        belief_dist = self._get_belief(play_state, viewer, auction)

        # 2. Collect visible info for PIMC
        visible_cards_np = BeliefNetwork.encode_visible_cards(play_state, viewer)
        visible_cards_t = torch.tensor(visible_cards_np, dtype=torch.float32)

        hand_sizes = {d: len(play_state.hands[d]) for d in Direction}
        visible_hands = {}
        vis_map = play_state.visible_cards(viewer)
        for d, h in vis_map.items():
            v = torch.zeros(52, dtype=torch.float32)
            if h is not None:
                for card in h:
                    v[card.index] = 1.0
            visible_hands[d] = v

        played_t = torch.zeros(52, dtype=torch.float32)
        for c in play_state.cards_played():
            played_t[c.index] = 1.0

        # 3. Sample worlds
        worlds = self.sampler.sample_worlds(
            belief_dist=belief_dist,
            visible_cards=visible_cards_t,
            hand_sizes=hand_sizes,
            visible_hands=visible_hands,
            cards_played=played_t,
            num_samples=self.cfg.num_worlds,
        )  # (N, 4, 52)

        # 4. Evaluate each legal card across all worlds
        scores = self._evaluate_cards(
            play_state, legal_cards, worlds, viewer
        )  # (num_legal,) average tricks

        # 5. Select best
        if self.cfg.temperature <= 0:
            best_idx = int(scores.argmax().item())
        else:
            probs = torch.softmax(scores / self.cfg.temperature, dim=0)
            best_idx = int(torch.multinomial(probs, 1).item())

        chosen = legal_cards[best_idx]
        logger.debug(
            "PIMC search: %d legal cards, chose %r (avg tricks: %s)",
            len(legal_cards), chosen,
            ", ".join(f"{legal_cards[i]!r}={scores[i]:.2f}" for i in range(len(legal_cards))),
        )
        return chosen

    # -----------------------------------------------------------------
    # Belief net inference
    # -----------------------------------------------------------------

    def _get_belief(
        self,
        play_state: PlayState,
        viewer: Direction,
        auction: Auction,
    ) -> torch.Tensor:
        """Run the belief network and return (52, 2) probability tensor."""
        visible_np = BeliefNetwork.encode_visible_cards(play_state, viewer)
        play_seq_np = BeliefNetwork.encode_play_sequence(play_state)
        contract_np = BeliefNetwork.encode_contract(play_state)
        auction_np = encode_auction_flat(auction)

        visible_t = torch.tensor(visible_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        auction_t = torch.tensor(auction_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        contract_t = torch.tensor(contract_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        if play_seq_np.shape[0] > 0:
            play_seq_t = torch.tensor(play_seq_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            play_seq_t = torch.zeros(1, 0, 61, dtype=torch.float32, device=self.device)

        logits = self.belief_net(visible_t, play_seq_t, auction_t, contract_t)
        return torch.sigmoid(logits.squeeze(0))  # (52, 2)

    # -----------------------------------------------------------------
    # Batch trick estimation
    # -----------------------------------------------------------------

    def _evaluate_cards(
        self,
        play_state: PlayState,
        legal_cards: list[Card],
        worlds: torch.Tensor,
        viewer: Direction,
    ) -> torch.Tensor:
        """Evaluate each legal card by averaging trick estimates over worlds.

        Batches all (num_legal * num_worlds) evaluations into a single
        GPU forward pass.

        Args:
            play_state: current state.
            legal_cards: list of legal cards to evaluate.
            worlds: (N, 4, 52) sampled deals.
            viewer: acting player.

        Returns:
            (num_legal,) tensor of average estimated tricks per card.
        """
        N = worlds.size(0)
        L = len(legal_cards)

        # Build input batch of shape (L * N, FULL_DEAL_DIM=222)
        # Layout: 4*52 hands (208) + level one-hot (7) + strain one-hot (5) + vul (2)
        contract = play_state.contract

        level_oh = torch.zeros(7, dtype=torch.float32)
        level_oh[contract.level - 1] = 1.0

        strain_oh = torch.zeros(5, dtype=torch.float32)
        strain_oh[contract.strain.value] = 1.0

        # Vulnerability defaults (not stored on PlayState, use zeros as
        # placeholder -- the trick estimator is tolerant of this).
        vul_enc = torch.zeros(2, dtype=torch.float32)
        contract_tail = torch.cat([level_oh, strain_oh, vul_enc])  # (14,)

        player = play_state.current_player

        batch_parts: list[torch.Tensor] = []
        for card in legal_cards:
            for k in range(N):
                # Simulate playing this card: remove it from the
                # player's hand in the sampled world.
                world = worlds[k].clone()  # (4, 52)
                world[player.value, card.index] = 0.0
                deal_flat = world.reshape(-1)  # (208,)
                x = torch.cat([deal_flat, contract_tail])  # (222,)
                batch_parts.append(x)

        batch = torch.stack(batch_parts).to(self.device)  # (L*N, 222)

        # Single forward pass
        trick_preds = self.trick_estimator(batch)  # (L*N, 1) or (L*N,)
        trick_preds = trick_preds.view(L, N)

        # Average over worlds for each legal card
        mean_tricks = trick_preds.mean(dim=1)  # (L,)

        # Flip sign for defenders (they want fewer declarer tricks)
        declarer_pair = play_state.contract.declarer.pair
        if viewer.pair != declarer_pair:
            mean_tricks = -mean_tricks

        return mean_tricks.cpu()

    # -----------------------------------------------------------------
    # Simple fallback (no trick estimator)
    # -----------------------------------------------------------------

    @staticmethod
    def heuristic_card_score(
        play_state: PlayState,
        card: Card,
    ) -> float:
        """Quick heuristic score for a card when no trick estimator is available.

        Higher is better for the current player's side.
        """
        trick = play_state.current_trick
        trump = play_state.trump

        score = 0.0

        if not trick.cards:
            # Leading: prefer high cards in long suits
            player = play_state.current_player
            hand = play_state.hands[player]
            suit_len = hand.suit_length(card.suit)
            score += suit_len * 0.5 + card.rank.value * 0.1
        else:
            # Following: prefer winning cheaply or discarding low
            lead_suit = trick.lead_suit
            if card.suit == lead_suit:
                # In suit
                best_rank = max(c.rank for _, c in trick.cards if c.suit == lead_suit)
                if card.rank > best_rank:
                    score += 5.0 - card.rank.value * 0.01  # win cheap
                else:
                    score += -card.rank.value * 0.1  # lose small
            elif trump is not None and Strain.from_suit(card.suit) == trump:
                # Trumping
                score += 3.0
            else:
                # Discarding: prefer low cards
                score += -card.rank.value * 0.1

        return score
