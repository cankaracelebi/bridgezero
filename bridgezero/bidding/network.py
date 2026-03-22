"""Full-capacity bidding network: Transformer encoder with policy and value heads.

Architecture overview
---------------------
1. **Hand embedding** -- ``Linear(52 -> d_model)`` projects the 52-dim binary
   hand vector into the model dimension.
2. **Auction token embedding** -- ``Embedding(num_calls+1, d_model)`` maps each
   call index (including a PAD token at index ``num_calls``) into d_model.
3. **Relative position embedding** -- ``Embedding(4, d_model)`` encodes who
   made each call (self / LHO / partner / RHO).
4. **Sinusoidal temporal position** -- standard sin/cos encoding of the
   absolute time-step in the auction.
5. **CLS token** -- a learnable vector prepended to the sequence; after the
   Transformer, its output serves as the latent representation ``h``.
6. **Transformer encoder** -- ``num_layers`` standard layers
   (``d_model``, ``nhead``, ``dim_ff``), with pre-LN for training stability.
7. **Policy head** -- ``MLP(d_model -> d_model -> num_calls)`` producing
   logits over all 38 possible calls, masked by legality.
8. **Value head** -- ``MLP(d_model -> d_model -> 1)`` estimating expected
   payoff.

The ``forward()`` method returns ``(policy_logits, value, latent_h)`` where
``latent_h`` is the *raw* CLS output (before the heads).  Probes attach to
``latent_h.detach()`` externally.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.engine.types import NUM_CALLS


# ---------------------------------------------------------------------------
# Positional encoding (sinusoidal)
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al. 2017).

    Registers a buffer of shape ``(max_len, d_model)`` and adds it to the
    input at each forward call.
    """

    def __init__(self, d_model: int, max_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Store as (1, max_len, d_model) for easy broadcasting over the batch dim
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to ``x`` of shape ``(batch, seq_len, d_model)``."""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# BiddingNetwork
# ---------------------------------------------------------------------------

class BiddingNetwork(nn.Module):
    """Transformer-based bidding network with policy and value heads.

    Parameters
    ----------
    d_model : int
        Hidden dimension throughout the model (default 512).
    nhead : int
        Number of attention heads (default 8).
    num_layers : int
        Number of Transformer encoder layers (default 6).
    dim_ff : int
        Feed-forward inner dimension (default 2048).
    max_auction_len : int
        Maximum auction sequence length to support (default 80).
    num_calls : int
        Size of the call vocabulary (default 38; pass/X/XX + 35 bids).
    dropout : float
        Dropout probability (default 0.1).
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_ff: int = 2048,
        max_auction_len: int = 80,
        num_calls: int = NUM_CALLS,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_calls = num_calls

        # -- Embeddings --------------------------------------------------------

        # Hand: 52 binary features -> d_model
        self.hand_proj = nn.Sequential(
            nn.Linear(52, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )

        # Auction call tokens (0..37 = calls, 38 = PAD)
        self.call_embed = nn.Embedding(num_calls + 1, d_model, padding_idx=num_calls)

        # Relative position: who made each call (0=self, 1=LHO, 2=partner, 3=RHO)
        self.position_embed = nn.Embedding(4, d_model)

        # Sinusoidal temporal encoding over the full sequence (CLS + auction)
        # +2 to have room for the CLS prefix and the hand token
        self.temporal_pe = SinusoidalPositionalEncoding(
            d_model, max_len=max_auction_len + 2, dropout=dropout,
        )

        # Learnable CLS token -- shape (1, 1, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # -- Transformer encoder -----------------------------------------------

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-LN for stable training
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(d_model),  # final LN on output
        )

        # -- Output heads -------------------------------------------------------

        # Policy head: d_model -> d_model -> num_calls
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_calls),
        )

        # Value head: d_model -> d_model -> 1
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

        self._init_weights()

    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Xavier-uniform for linear layers, normal for embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])

    # ------------------------------------------------------------------

    def forward(
        self,
        hand: torch.Tensor,
        auction_tokens: torch.Tensor,
        auction_positions: torch.Tensor,
        auction_mask: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        hand : FloatTensor, shape ``(B, 52)``
            Binary card indicators.
        auction_tokens : LongTensor, shape ``(B, S)``
            Call indices (0-37) with PAD_TOKEN (38) for padding.
        auction_positions : LongTensor, shape ``(B, S)``
            Relative seat id (0-3) for each call.
        auction_mask : BoolTensor, shape ``(B, S)``
            ``True`` for **padding** positions (standard Transformer convention).
        legal_mask : BoolTensor, shape ``(B, 38)``
            ``True`` for legal calls.

        Returns
        -------
        policy_logits : FloatTensor, shape ``(B, num_calls)``
            Raw logits masked so that illegal calls get ``-inf``.
        value : FloatTensor, shape ``(B, 1)``
            Estimated value (unbounded; tanh applied during training if needed).
        latent_h : FloatTensor, shape ``(B, d_model)``
            CLS-pooled latent vector -- probes attach here with stop-gradient.
        """
        B = hand.size(0)
        S = auction_tokens.size(1)

        # -- Build sequence tokens ------------------------------------------
        # Hand token: project the 52-dim vector                 (B, 1, d)
        hand_tok = self.hand_proj(hand).unsqueeze(1)

        # Auction tokens: embed call ids + relative positions   (B, S, d)
        call_emb = self.call_embed(auction_tokens)        # (B, S, d)
        pos_emb = self.position_embed(auction_positions)  # (B, S, d)
        auction_emb = call_emb + pos_emb                  # (B, S, d)

        # CLS token: expand over batch                          (B, 1, d)
        cls = self.cls_token.expand(B, -1, -1)

        # Concatenate: [CLS, hand, auction_0, auction_1, ...]  (B, 2+S, d)
        seq = torch.cat([cls, hand_tok, auction_emb], dim=1)

        # -- Temporal positional encoding ------------------------------------
        seq = self.temporal_pe(seq)  # (B, 2+S, d)

        # -- Build attention mask for the Transformer ------------------------
        # We need a key-padding mask of shape (B, 2+S).
        # CLS and hand tokens are never padded (False); auction padding
        # positions carry True from the input auction_mask.
        prefix_mask = torch.zeros(B, 2, dtype=torch.bool, device=hand.device)
        full_mask = torch.cat([prefix_mask, auction_mask], dim=1)  # (B, 2+S)

        # -- Transformer forward ---------------------------------------------
        out = self.transformer(seq, src_key_padding_mask=full_mask)  # (B, 2+S, d)

        # -- Pool from CLS token (position 0) --------------------------------
        latent_h = out[:, 0, :]  # (B, d)

        # -- Heads ------------------------------------------------------------
        policy_logits = self.policy_head(latent_h)  # (B, num_calls)
        value = self.value_head(latent_h)            # (B, 1)

        # Mask illegal actions to -inf so softmax gives them zero probability
        policy_logits = policy_logits.masked_fill(~legal_mask, float("-inf"))

        return policy_logits, value, latent_h

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
