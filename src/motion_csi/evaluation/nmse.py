"""Normalized Mean Squared Error (NMSE) evaluation metrics for complex CSI.

Canonical evaluation definition (Plan Section 4.1):

    NMSE = sum ||H_hat - H||_F^2 / sum ||H||_F^2
    NMSE_dB = 10 * log10(NMSE)

Per-sample mean NMSE (matching training loss in Plan Section 3.4) is also
exposed separately under an explicit name so the two aggregations are never
conflated.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _to_complex128_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.complex128, copy=False)
    return np.asarray(x, dtype=np.complex128)


def compute_nmse(
    h_pred: np.ndarray | torch.Tensor,
    h_true: np.ndarray | torch.Tensor,
    eps: float = 1e-15,
) -> dict[str, float]:
    """Compute canonical aggregate NMSE (linear and dB) over all samples."""
    pred = _to_complex128_numpy(h_pred)
    true = _to_complex128_numpy(h_true)
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: h_pred {pred.shape} vs h_true {true.shape}")

    err_power = float(np.sum(np.abs(pred - true) ** 2))
    sig_power = float(np.sum(np.abs(true) ** 2))
    if sig_power <= 0.0:
        raise ValueError("Target CSI signal power is zero; cannot compute NMSE.")

    nmse_linear = err_power / max(sig_power, eps)
    nmse_db = 10.0 * math.log10(max(nmse_linear, eps))
    return {
        "nmse_linear": float(nmse_linear),
        "nmse_db": float(nmse_db),
    }


def compute_sample_mean_nmse(
    h_pred: np.ndarray | torch.Tensor,
    h_true: np.ndarray | torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute sample-wise averaged NMSE matching the training loss definition."""
    pred = _to_complex128_numpy(h_pred)
    true = _to_complex128_numpy(h_true)
    if pred.shape != true.shape or pred.ndim < 2:
        raise ValueError(f"Expected matching arrays [N, ...], got {pred.shape} and {true.shape}")

    axes = tuple(range(1, pred.ndim))
    err_per_sample = np.sum(np.abs(pred - true) ** 2, axis=axes)
    sig_per_sample = np.sum(np.abs(true) ** 2, axis=axes)
    nmse_per_sample = err_per_sample / (sig_per_sample + eps)
    mean_lin = float(np.mean(nmse_per_sample))
    return {
        "sample_mean_nmse_linear": mean_lin,
        "sample_mean_nmse_db": float(10.0 * math.log10(max(mean_lin, 1e-15))),
        "min_sample_power": float(np.min(sig_per_sample)),
    }


def evaluate_nmse_by_speed(
    h_pred: np.ndarray | torch.Tensor,
    h_true: np.ndarray | torch.Tensor,
    speeds: np.ndarray,
) -> dict[str, Any]:
    """Compute overall and per-speed aggregate NMSE."""
    pred = _to_complex128_numpy(h_pred)
    true = _to_complex128_numpy(h_true)
    spd = np.round(np.asarray(speeds, dtype=np.float64), 4)
    if spd.shape[0] != pred.shape[0]:
        raise ValueError(f"speeds length {spd.shape[0]} != batch size {pred.shape[0]}")

    results: dict[str, Any] = {"overall": compute_nmse(pred, true), "per_speed": {}}
    for v in sorted(float(x) for x in np.unique(spd)):
        mask = np.isclose(spd, v, atol=1e-4)
        results["per_speed"][f"{v:.1f}"] = compute_nmse(pred[mask], true[mask])
    return results
