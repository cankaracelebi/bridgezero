"""Neural trick estimator: fast DDS replacement for PIMC search.

Input : full deal (4 x 52 binary as if perfect information) + contract info
Output: estimated tricks for declarer (scalar, 0-13)

Trained on DDS results.  Used as the leaf evaluator in belief-state PIMC
search during card play.

Input layout (222 dims):
    4 * 52 = 208  : one-hot hands for N, E, S, W
    7             : contract level one-hot (1-7)
    5             : contract strain one-hot (C, D, H, S, NT)
    2             : vulnerability (declarer vul, defender vul)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridgezero.cardplay.encoder import FULL_DEAL_DIM  # 222


class TrickEstimator(nn.Module):
    """Neural network that estimates declarer tricks from a full deal.

    Architecture: MLP  222 -> 512 -> 512 -> 512 -> 1
    Output is sigmoid * 13 to give a value in [0, 13].

    Parameters
    ----------
    input_dim : int
        Input dimension (default 222 = 4*52 + 7 + 5 + 2).
    hidden_dim : int
        Width of hidden layers (default 512).
    num_hidden : int
        Number of hidden layers (default 3).
    """

    def __init__(
        self,
        input_dim: int = FULL_DEAL_DIM,
        hidden_dim: int = 512,
        num_hidden: int = 3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim

        layers: list[nn.Module] = []

        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(num_hidden - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())

        self.trunk = nn.Sequential(*layers)

        # Output: single scalar
        self.output_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Output head: small init for near-neutral starting prediction
        nn.init.xavier_uniform_(self.output_head.weight, gain=0.1)
        nn.init.constant_(self.output_head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate declarer tricks.

        Parameters
        ----------
        x : Tensor [batch, input_dim]
            Full deal encoding (4 hands + contract + vulnerability).

        Returns
        -------
        Tensor [batch, 1] -- estimated tricks in range [0, 13].
        """
        h = self.trunk(x)
        raw = self.output_head(h)
        # Sigmoid * 13 constrains output to [0, 13]
        tricks = torch.sigmoid(raw) * 13.0
        return tricks

    def predict_tricks(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience: return squeezed scalar predictions.

        Parameters
        ----------
        x : Tensor [batch, input_dim]

        Returns
        -------
        Tensor [batch] -- estimated tricks (0-13 range).
        """
        return self.forward(x).squeeze(-1)

    @torch.no_grad()
    def batch_evaluate(
        self,
        x: torch.Tensor,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Evaluate a large batch in chunks (for PIMC search).

        Avoids OOM when evaluating many worlds x legal cards at once.

        Parameters
        ----------
        x : Tensor [N, input_dim]
        chunk_size : int
            Maximum batch size per forward pass.

        Returns
        -------
        Tensor [N] -- estimated tricks.
        """
        self.eval()
        results = []
        for i in range(0, x.size(0), chunk_size):
            chunk = x[i : i + chunk_size]
            tricks = self.predict_tricks(chunk)
            results.append(tricks)
        return torch.cat(results, dim=0)
