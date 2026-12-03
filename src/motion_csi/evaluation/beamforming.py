"""Single-user MISO-OFDM Maximum Ratio Transmission (MRT) beamforming evaluation.

Follows Plan Section 4.2 with strict training-power calibration:

    w_hat   = conj(h_hat) / ||h_hat||_2         (unit-norm MRT precoder)
    rho     = 10^(SNR_ref_dB / 10) / P_H        (calibrated by training P_H = E_train[|h|^2])
    SNR_eff = rho * |h_true^T w_hat|^2
    R       = mean_subcarrier log2(1 + SNR_eff)

By Cauchy-Schwarz, for every sample and subcarrier:

    |h_true^T w_hat|^2 <= ||h_true||_2^2 = |h_true^T w_oracle|^2

so Oracle current-CSI MRT rate is guaranteed >= any predicted/Last-CSI MRT rate
up to floating-point rounding tolerance.
"""

from __future__ import annotations

import numpy as np
import torch


def _to_complex128_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.complex128, copy=False)
    return np.asarray(x, dtype=np.complex128)


def calibrate_mrt_rho(snr_ref_db: float, train_mean_power: float) -> float:
    """Compute ``rho = 10^(snr_ref_db / 10) / P_H`` calibrated by training ``P_H``."""
    if train_mean_power <= 0.0:
        raise ValueError(f"train_mean_power P_H must be positive, got {train_mean_power}")
    snr_lin = 10.0 ** (float(snr_ref_db) / 10.0)
    return float(snr_lin / float(train_mean_power))


def design_mrt_precoder(
    h_est: np.ndarray | torch.Tensor,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute unit-norm MRT precoder ``w_hat = conj(h_est) / ||h_est||_2``.

    Parameters
    ----------
    h_est:
        Predicted or true CSI array of shape ``[..., F, Nt]``.

    Returns
    -------
    np.ndarray
        ``complex128`` precoder array of shape ``[..., F, Nt]`` with unit L2
        norm along the last (antenna) axis wherever ``||h_est||_2 > eps``.
    """
    h = _to_complex128_numpy(h_est)
    if h.ndim < 2:
        raise ValueError(f"Expected h_est with shape [..., F, Nt], got {h.shape}")
    norms = np.linalg.norm(h, axis=-1, keepdims=True)
    w = np.where(norms > eps, np.conj(h) / np.maximum(norms, eps), 0.0 + 0.0j)
    return w


def evaluate_mrt_beamforming(
    h_pred: np.ndarray | torch.Tensor,
    h_true: np.ndarray | torch.Tensor,
    *,
    snr_ref_db: float,
    train_mean_power: float,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Evaluate single-user MRT achievable rate and normalized beamforming gain.

    Parameters
    ----------
    h_pred:
        Predicted (or Last/Oracle) CSI, shape ``[N, F, Nt]``.
    h_true:
        Ground-truth future CSI, shape ``[N, F, Nt]``.
    snr_ref_db:
        Reference per-antenna SISO SNR in dB (e.g. ``0, 10, 20`` dB).
    train_mean_power:
        Training-split average channel element power ``P_H = E_train[|h|^2]``.
    """
    pred = _to_complex128_numpy(h_pred)
    true = _to_complex128_numpy(h_true)
    if pred.shape != true.shape or pred.ndim != 3:
        raise ValueError(
            f"Expected 3D arrays [N, F, Nt] with matching shapes, got {pred.shape} and {true.shape}"
        )

    rho = calibrate_mrt_rho(snr_ref_db=snr_ref_db, train_mean_power=train_mean_power)

    # Predicted MRT precoder evaluated on true future channel
    w_pred = design_mrt_precoder(pred, eps=eps)
    # Effective scalar channel: h_true^T w_pred = sum_m h_true[..., m] * w_pred[..., m]
    eff_pred = np.sum(true * w_pred, axis=-1)  # [N, F]
    gain_pred = np.abs(eff_pred) ** 2  # [N, F]

    # Oracle MRT precoder: |h_true^T w_oracle|^2 = ||h_true||_2^2
    w_oracle = design_mrt_precoder(true, eps=eps)
    eff_oracle = np.sum(true * w_oracle, axis=-1)  # [N, F]
    gain_oracle = np.abs(eff_oracle) ** 2  # [N, F]

    snr_eff_pred = rho * gain_pred
    snr_eff_oracle = rho * gain_oracle

    rate_pred_nf = np.log2(1.0 + snr_eff_pred)  # [N, F]
    rate_oracle_nf = np.log2(1.0 + snr_eff_oracle)  # [N, F]

    # Sample-level subcarrier-averaged rates
    rate_pred_n = np.mean(rate_pred_nf, axis=-1)
    rate_oracle_n = np.mean(rate_oracle_nf, axis=-1)

    norm_bf_gain = np.where(gain_oracle > eps, gain_pred / np.maximum(gain_oracle, eps), 1.0)
    max_oracle_violation = float(np.max(rate_pred_nf - rate_oracle_nf))

    mean_rate = float(np.mean(rate_pred_n))
    mean_oracle_rate = float(np.mean(rate_oracle_n))

    return {
        "snr_ref_db": float(snr_ref_db),
        "rho": float(rho),
        "rate_bps_hz": mean_rate,
        "oracle_rate_bps_hz": mean_oracle_rate,
        "rate_gap_bps_hz": float(mean_oracle_rate - mean_rate),
        "rate_ratio_to_oracle": float(mean_rate / max(mean_oracle_rate, eps)),
        "normalized_bf_gain": float(np.mean(norm_bf_gain)),
        "max_pointwise_oracle_violation": max_oracle_violation,
    }
