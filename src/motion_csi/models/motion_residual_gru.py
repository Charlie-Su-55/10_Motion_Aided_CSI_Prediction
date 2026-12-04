"""B3 proposal: Lightweight Motion-Aided GRU conditioned strictly on scalar speed.

Level A scientific invariant:
    Only scalar speed ``speed_norm`` (derived from ``||v||_2``) is provided as
    motion input; no 2D position or heading is used.

Supported fusion mechanisms:
    - ``fusion="concat"``: Plan Section 3.3 late-fusion concatenation
      ``Linear(hidden_size + motion_embed_dim, input_dim)`` (62,448 params).
    - ``fusion="film"``: Lightweight FiLM (multiplicative scale + shift) speed
      modulation applied to both projected CSI inputs entering the GRU and the
      final GRU hidden state (62,704 params). Because complex Rayleigh/CDL CSI
      is zero-mean and random-phase, multiplicative FiLM modulation allows
      scalar speed to adapt temporal smoothing vs. Doppler extrapolation
      bandwidth without violating complex phase symmetry.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from motion_csi.models.gru import CSIOnlyGRU, count_trainable_parameters


class MotionResidualGRU(nn.Module):
    """Lightweight speed-conditioned GRU supporting late-concat and FiLM fusion."""

    def __init__(
        self,
        input_dim: int = 256,
        proj_dim: int = 64,
        hidden_size: int = 64,
        num_layers: int = 1,
        motion_embed_dim: int = 16,
        fusion: Literal["concat", "film"] = "film",
        dropout: float = 0.0,
        residual: bool = False,
        bounded_film: bool = False,
    ) -> None:
        super().__init__()
        if fusion not in ("concat", "film"):
            raise ValueError(f"Unsupported fusion='{fusion}'. Expected 'concat' or 'film'.")
        if input_dim <= 0 or proj_dim <= 0 or hidden_size <= 0 or motion_embed_dim <= 0:
            raise ValueError("All model dimensions must be strictly positive.")

        self.input_dim = int(input_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.motion_embed_dim = int(motion_embed_dim)
        self.fusion = fusion
        self.residual = bool(residual)
        self.bounded_film = bool(bounded_film)

        self.in_proj = nn.Linear(self.input_dim, self.proj_dim)
        gru_dropout = float(dropout) if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.motion_mlp = nn.Sequential(
            nn.Linear(1, self.motion_embed_dim),
            nn.GELU(),
            nn.Linear(self.motion_embed_dim, self.motion_embed_dim),
        )

        if self.fusion == "concat":
            self.film_in = None
            self.film_out = None
            self.out_head = nn.Linear(self.hidden_size + self.motion_embed_dim, self.input_dim)
        else:
            # Zero-initialized FiLM layers start cleanly as identity modulation (1 + 0) * x + 0
            self.film_in = nn.Linear(self.motion_embed_dim, 2 * self.proj_dim)
            self.film_out = nn.Linear(self.motion_embed_dim, 2 * self.hidden_size)
            nn.init.zeros_(self.film_in.weight)
            nn.init.zeros_(self.film_in.bias)
            nn.init.zeros_(self.film_out.weight)
            nn.init.zeros_(self.film_out.bias)
            self.out_head = nn.Linear(self.hidden_size, self.input_dim)

    def forward(
        self,
        csi_hist: torch.Tensor,
        speed_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict future normalized flat CSI ``[B, input_dim]``.

        Parameters
        ----------
        csi_hist:
            Normalized real/imag CSI history, shape ``[B, L, input_dim]``.
        speed_norm:
            Normalized scalar speed per sample, shape ``[B]`` or ``[B, 1]``.
        """
        if csi_hist.ndim != 3 or csi_hist.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected csi_hist of shape [B, L, {self.input_dim}], got {tuple(csi_hist.shape)}"
            )
        if speed_norm is None:
            raise ValueError("MotionResidualGRU requires scalar speed_norm input.")

        if speed_norm.ndim == 1:
            speed_in = speed_norm.unsqueeze(-1)
        elif speed_norm.ndim == 2 and speed_norm.shape[-1] == 1:
            speed_in = speed_norm
        else:
            raise ValueError(
                f"Expected scalar speed_norm of shape [B] or [B, 1], got {tuple(speed_norm.shape)}"
            )

        motion_emb = self.motion_mlp(speed_in.to(dtype=csi_hist.dtype))  # [B, motion_embed_dim]
        proj = self.in_proj(csi_hist)  # [B, L, proj_dim]

        if self.fusion == "film":
            assert self.film_in is not None and self.film_out is not None
            gamma_in, beta_in = self.film_in(motion_emb).chunk(2, dim=-1)  # [B, proj_dim]
            if self.bounded_film:
                gamma_in = torch.tanh(gamma_in)
                beta_in = torch.tanh(beta_in)
            proj = proj * (1.0 + gamma_in.unsqueeze(1)) + beta_in.unsqueeze(1)
            gru_out, _ = self.gru(proj)  # [B, L, hidden_size]
            feat = gru_out[:, -1, :]  # [B, hidden_size]
            gamma_out, beta_out = self.film_out(motion_emb).chunk(2, dim=-1)
            if self.bounded_film:
                gamma_out = torch.tanh(gamma_out)
                beta_out = torch.tanh(beta_out)
            feat_mod = feat * (1.0 + gamma_out) + beta_out
            out = self.out_head(feat_mod)
        else:
            gru_out, _ = self.gru(proj)
            feat = gru_out[:, -1, :]
            fused = torch.cat([feat, motion_emb], dim=-1)
            out = self.out_head(fused)

        if self.residual:
            return csi_hist[:, -1, :] + out
        return out

    def num_parameters(self) -> int:
        return count_trainable_parameters(self)


def build_param_matched_csi_gru(
    input_dim: int = 256,
    proj_dim: int = 68,
    hidden_size: int = 67,
    num_layers: int = 1,
    dropout: float = 0.0,
    residual: bool = False,
) -> CSIOnlyGRU:
    """Build a CSI-only GRU matched within <0.5% of MotionResidualGRU's parameter budget.

    Default ``proj_dim=68, hidden_size=67`` yields ``62,421`` parameters, matching
    both ``MotionResidualGRU(fusion='concat')`` (``62,448``, -0.04%) and
    ``MotionResidualGRU(fusion='film')`` (``62,704``, -0.45%).
    """
    return CSIOnlyGRU(
        input_dim=input_dim,
        proj_dim=proj_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        residual=residual,
    )
