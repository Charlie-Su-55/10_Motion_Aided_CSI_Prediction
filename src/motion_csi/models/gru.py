"""B2 baseline: Lightweight CSI-only GRU predictor.

Follows Plan Section 3.2 & 3.3:
    1. Flatten complex CSI into real/imag vector of size ``input_dim = 2 * F * Nt`` (256).
    2. Project via ``Linear(input_dim, proj_dim)``.
    3. Encode temporal evolution via ``GRU(proj_dim, hidden_size, num_layers=1)``.
    4. Predict future CSI directly or as residual ``H_hat = H_last + Delta_H``.

Supports flexible ``proj_dim`` / ``hidden_size`` so Week 4 can match parameter
count within ~5% of the Motion-Aided Residual GRU for strictly fair comparison.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CSIOnlyGRU(nn.Module):
    """Lightweight CSI-only GRU baseline (B2) with optional residual skip."""

    def __init__(
        self,
        input_dim: int = 256,
        proj_dim: int = 64,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or proj_dim <= 0 or hidden_size <= 0 or num_layers <= 0:
            raise ValueError("Model dimensions and num_layers must be strictly positive.")

        self.input_dim = int(input_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.residual = bool(residual)

        self.in_proj = nn.Linear(self.input_dim, self.proj_dim)
        gru_dropout = float(dropout) if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.out_head = nn.Linear(self.hidden_size, self.input_dim)

    def forward(
        self,
        csi_hist: torch.Tensor,
        speed_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict future normalized flat CSI ``[B, input_dim]`` from ``[B, L, input_dim]``.

        Parameters
        ----------
        csi_hist:
            Normalized real/imag CSI history, shape ``[B, L, input_dim]``.
        speed_norm:
            Ignored by CSI-only GRU; accepted for uniform trainer interface.
        """
        _ = speed_norm
        if csi_hist.ndim != 3 or csi_hist.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected csi_hist of shape [B, L, {self.input_dim}], got {tuple(csi_hist.shape)}"
            )

        proj = self.in_proj(csi_hist)  # [B, L, proj_dim]
        gru_out, _ = self.gru(proj)  # [B, L, hidden_size]
        feat = gru_out[:, -1, :]  # [B, hidden_size]
        delta = self.out_head(feat)  # [B, input_dim]

        if self.residual:
            return csi_hist[:, -1, :] + delta
        return delta

    def num_parameters(self) -> int:
        return count_trainable_parameters(self)
