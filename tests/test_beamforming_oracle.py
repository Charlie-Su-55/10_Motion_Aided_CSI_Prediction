"""Tests for P_H-calibrated MRT beamforming evaluation, Oracle bound, and Week 2 baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.dataset import CSISequenceDataset
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import load_split_manifest
from motion_csi.evaluation.beamforming import (
    calibrate_mrt_rho,
    design_mrt_precoder,
    evaluate_mrt_beamforming,
)
from motion_csi.evaluation.nmse import compute_nmse
from motion_csi.models.linear_ar import ComplexARPredictor, LinearExtrapolationPredictor
from motion_csi.models.persistence import LastCSIPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_NPZ = REPO_ROOT / "data" / "cdl_smoke.npz"
SMOKE_SPLITS_DIR = REPO_ROOT / "data" / "cdl_smoke_splits_seed42"


def test_mrt_precoder_unit_norm_and_zero_guard() -> None:
    rng = np.random.default_rng(7)
    h = (rng.normal(size=(5, 16, 8)) + 1j * rng.normal(size=(5, 16, 8))).astype(np.complex64)
    h[0, 0, :] = 0.0 + 0.0j  # degenerate zero vector

    w = design_mrt_precoder(h)
    norms = np.linalg.norm(w, axis=-1)
    assert norms[0, 0] == 0.0
    np.testing.assert_allclose(norms[1:], 1.0, atol=1e-12)


def test_mrt_rho_calibration_and_phase_scale_invariance() -> None:
    rng = np.random.default_rng(11)
    # Construct channel with arbitrary mean power P_H ~= 4.5
    scale = np.sqrt(4.5 / 2.0)
    h_true = (scale * rng.normal(size=(200, 16, 8)) + 1j * scale * rng.normal(size=(200, 16, 8))).astype(
        np.complex64
    )
    p_h = float(np.mean(np.abs(h_true.astype(np.complex128)) ** 2))
    rho_10db = calibrate_mrt_rho(snr_ref_db=10.0, train_mean_power=p_h)

    # Average effective SNR for Oracle MRT with Nt=8 must equal Nt * 10^(10/10) = 80.0
    w_oracle = design_mrt_precoder(h_true)
    snr_eff_oracle = rho_10db * (np.abs(np.sum(h_true.astype(np.complex128) * w_oracle, axis=-1)) ** 2)
    assert float(np.mean(snr_eff_oracle)) == pytest.approx(8.0 * 10.0, rel=1e-6)

    # Exact Oracle equality + invariance to global complex scalar factor
    res_oracle = evaluate_mrt_beamforming(h_true, h_true, snr_ref_db=10.0, train_mean_power=p_h)
    res_scaled = evaluate_mrt_beamforming(
        (2.5 * np.exp(1j * 1.23)) * h_true, h_true, snr_ref_db=10.0, train_mean_power=p_h
    )
    assert res_oracle["rate_gap_bps_hz"] == pytest.approx(0.0, abs=1e-12)
    assert res_oracle["normalized_bf_gain"] == pytest.approx(1.0, abs=1e-12)
    assert res_scaled["rate_bps_hz"] == pytest.approx(res_oracle["rate_bps_hz"], abs=1e-6)

    # Arbitrary wrong predictions must strictly obey Oracle >= Pred pointwise
    h_random = (rng.normal(size=h_true.shape) + 1j * rng.normal(size=h_true.shape)).astype(np.complex64)
    res_rand = evaluate_mrt_beamforming(h_random, h_true, snr_ref_db=10.0, train_mean_power=p_h)
    assert res_rand["max_pointwise_oracle_violation"] <= 1e-10
    assert res_rand["oracle_rate_bps_hz"] > res_rand["rate_bps_hz"]
    assert 0.0 <= res_rand["normalized_bf_gain"] < 0.3


def test_week2_baselines_oracle_bound_and_nmse_behavior() -> None:
    assert SMOKE_NPZ.is_file(), f"Missing {SMOKE_NPZ}"
    assert (SMOKE_SPLITS_DIR / "splits.json").is_file(), f"Missing splits in {SMOKE_SPLITS_DIR}"

    arrays, _ = load_csi_npz(SMOKE_NPZ)
    manifest = load_split_manifest(SMOKE_SPLITS_DIR / "splits.json")
    normalizer = ChannelNormalizer.load_json(SMOKE_SPLITS_DIR / "normalizer.json")
    p_h = normalizer.train_mean_power

    last_csi = LastCSIPredictor()
    lin_extrap = LinearExtrapolationPredictor()

    for noisy_flag, hist_snr in ((False, None), (True, 15.0)):
        last_csi_nmse_by_p: dict[int, float] = {}

        for p in (1, 2, 4):
            train_ds = CSISequenceDataset.from_manifest(
                arrays,
                manifest,
                "train",
                normalizer,
                history_length=8,
                prediction_horizon=p,
                noisy_history=noisy_flag,
                history_snr_db=hist_snr,
            )
            test_ds = CSISequenceDataset.from_manifest(
                arrays,
                manifest,
                "test",
                normalizer,
                history_length=8,
                prediction_horizon=p,
                noisy_history=noisy_flag,
                history_snr_db=hist_snr,
            )

            h_hist_tr, h_tgt_tr, _, _ = train_ds.get_complex_windows()
            h_hist_te, h_tgt_te, _, _ = test_ds.get_complex_windows()

            ar2 = ComplexARPredictor(order=2, ridge_lambda=1e-4).fit(h_hist_tr, h_tgt_tr)

            preds = {
                "last_csi": last_csi.predict(h_hist_te, horizon=p),
                "linear_extrap": lin_extrap.predict(h_hist_te, horizon=p),
                "ar2": ar2.predict(h_hist_te, horizon=p),
            }

            nmse_last = compute_nmse(preds["last_csi"], h_tgt_te)["nmse_linear"]
            nmse_ar2 = compute_nmse(preds["ar2"], h_tgt_te)["nmse_linear"]
            last_csi_nmse_by_p[p] = nmse_last

            # Training-fitted AR(2) must beat Last CSI in NMSE on test split
            assert nmse_ar2 < nmse_last, (
                f"Expected AR(2) NMSE ({nmse_ar2:.5f}) < Last CSI ({nmse_last:.5f}) "
                f"for noisy={noisy_flag}, p={p}"
            )

            # Verify Oracle CSI >= predicted/last CSI across SNR grid within numerical tolerance
            for name, h_pred in preds.items():
                for snr_db in (0.0, 10.0, 20.0):
                    mrt = evaluate_mrt_beamforming(
                        h_pred, h_tgt_te, snr_ref_db=snr_db, train_mean_power=p_h
                    )
                    assert mrt["max_pointwise_oracle_violation"] <= 1e-6, (
                        f"Oracle bound violated for {name} (noisy={noisy_flag}, p={p}, snr={snr_db}): "
                        f"{mrt['max_pointwise_oracle_violation']}"
                    )
                    assert mrt["oracle_rate_bps_hz"] >= mrt["rate_bps_hz"] - 1e-6

        # Channel aging monotonicity: Last CSI NMSE increases with horizon p = 1 < 2 < 4
        assert last_csi_nmse_by_p[1] < last_csi_nmse_by_p[2] < last_csi_nmse_by_p[4]
