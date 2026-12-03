"""Training losses and differentiable denormalization for CSI prediction.

Implements the Plan Section 3.4 sample-weighted NMSE loss:

    L = mean_b [ ||H_hat_b - H_b||_F^2 / (||H_b||_F^2 + eps) ]

with ``eps = 1e-8`` and diagnostic tracking of low-energy samples.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from motion_csi.data.normalization import ChannelNormalizer


class DifferentiableDenormalizer(nn.Module):
    """Inverse-transforms standardized flat ``[B, 2*F*Nt]`` CSI to physical scale."""

    def __init__(self, normalizer: ChannelNormalizer, half_dim: int) -> None:
        super().__init__()
        self.half_dim = int(half_dim)
        self.register_buffer("mean_real", torch.tensor(normalizer.mean_real, dtype=torch.float32))
        self.register_buffer("std_real", torch.tensor(normalizer.std_real, dtype=torch.float32))
        self.register_buffer("mean_imag", torch.tensor(normalizer.mean_imag, dtype=torch.float32))
        self.register_buffer("std_imag", torch.tensor(normalizer.std_imag, dtype=torch.float32))

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Map standardized ``[..., 2*half_dim]`` back to physical real/imag units."""
        if x_norm.shape[-1] != 2 * self.half_dim:
            raise ValueError(
                f"Expected last dim {2 * self.half_dim}, got {x_norm.shape[-1]}."
            )
        re = x_norm[..., : self.half_dim] * self.std_real + self.mean_real
        im = x_norm[..., self.half_dim :] * self.std_imag + self.mean_imag
        return torch.cat([re, im], dim=-1)


class SampleNMSELoss(nn.Module):
    """Per-sample normalized MSE loss matching Plan Section 3.4."""

    def __init__(self, eps: float = 1e-8, low_power_threshold: float = 1e-4) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = float(eps)
        self.low_power_threshold = float(low_power_threshold)
        self._low_power_accum: torch.Tensor | None = None

    def reset_diagnostics(self) -> None:
        self._low_power_accum = None

    @property
    def low_power_sample_count(self) -> int:
        if self._low_power_accum is None:
            return 0
        return int(self._low_power_accum.item())

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute ``mean_b ||pred_b - target_b||_2^2 / (||target_b||_2^2 + eps)``.

        Works identically for flat real/imag ``[B, 2*F*Nt]`` and complex
        ``[B, F, Nt]`` tensors because ``||Re||^2 + ||Im||^2 == ||H||_F^2``.
        """
        if pred.shape != target.shape or pred.ndim < 2:
            raise ValueError(
                f"Expected matching tensors [B, ...], got pred={tuple(pred.shape)} vs target={tuple(target.shape)}"
            )
        reduce_dims = tuple(range(1, pred.ndim))
        if torch.is_complex(pred) or torch.is_complex(target):
            err_pow = torch.sum((pred - target).abs().square(), dim=reduce_dims)
            sig_pow = torch.sum(target.abs().square(), dim=reduce_dims)
        else:
            err_pow = torch.sum((pred - target).square(), dim=reduce_dims)
            sig_pow = torch.sum(target.square(), dim=reduce_dims)

        with torch.no_grad():
            batch_low = (sig_pow < self.low_power_threshold).sum()
            if self._low_power_accum is None:
                self._low_power_accum = batch_low
            else:
                self._low_power_accum = self._low_power_accum + batch_low

        return torch.mean(err_pow / (sig_pow + self.eps))
