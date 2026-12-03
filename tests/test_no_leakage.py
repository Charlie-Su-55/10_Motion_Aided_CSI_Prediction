"""Tests for strict trajectory-level split isolation and training-only normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.dataset import CSISequenceDataset
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import (
    load_split_manifest,
    make_trajectory_splits,
    verify_no_split_overlap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_NPZ = REPO_ROOT / "data" / "cdl_smoke.npz"
SMOKE_SPLITS_DIR = REPO_ROOT / "data" / "cdl_smoke_splits_seed42"


def test_trajectory_splits_stratified_disjoint_and_deterministic() -> None:
    N = 200
    tids = np.arange(N, dtype=np.int64)
    speeds = np.asarray(([0.5, 1.0, 2.0, 4.0] * 50), dtype=np.float32)

    m1 = make_trajectory_splits(tids, speeds, seed=42)
    m2 = make_trajectory_splits(tids, speeds, seed=42)
    m3 = make_trajectory_splits(tids, speeds, seed=99)

    assert m1 == m2
    assert m1.train_trajectory_ids != m3.train_trajectory_ids

    verify_no_split_overlap(m1, expected_total=N)
    assert len(m1.train_trajectory_ids) == 140
    assert len(m1.val_trajectory_ids) == 32
    assert len(m1.test_trajectory_ids) == 28

    for v_key in ("0.5", "1.0", "2.0", "4.0"):
        counts = m1.per_speed_counts[v_key]
        assert counts == {"total": 50, "train": 35, "val": 8, "test": 7}


def test_held_out_speed_routed_strictly_to_test() -> None:
    N = 80
    tids = np.arange(N, dtype=np.int64)
    speeds = np.asarray(([0.5, 1.0, 2.0, 4.0] * 20), dtype=np.float32)

    manifest = make_trajectory_splits(tids, speeds, seed=42, held_out_speeds=[4.0])
    verify_no_split_overlap(manifest, expected_total=N)

    train_speeds = set(np.round(speeds[manifest.indices_for("train")], 4).tolist())
    val_speeds = set(np.round(speeds[manifest.indices_for("val")], 4).tolist())
    test_speeds = set(np.round(speeds[manifest.indices_for("test")], 4).tolist())

    assert 4.0 not in train_speeds
    assert 4.0 not in val_speeds
    assert 4.0 in test_speeds
    assert manifest.per_speed_counts["4.0"] == {"total": 20, "train": 0, "val": 0, "test": 20}


def test_normalizer_invariant_to_val_test_perturbation_and_roundtrip() -> None:
    assert SMOKE_NPZ.is_file(), f"Missing {SMOKE_NPZ}"
    arrays, _ = load_csi_npz(SMOKE_NPZ)
    manifest = make_trajectory_splits(arrays["trajectory_id"], arrays["speed"], seed=42)

    train_idx = manifest.indices_for("train")
    val_idx = manifest.indices_for("val")
    test_idx = manifest.indices_for("test")

    norm_clean = ChannelNormalizer.fit(arrays["H"][train_idx], arrays["speed"][train_idx])

    # Perturb validation and test sets by 1000x; training-only normalizer must be bit-identical
    h_corrupted = arrays["H"].copy()
    h_corrupted[val_idx] *= 1000.0
    h_corrupted[test_idx] *= -500.0
    norm_after = ChannelNormalizer.fit(h_corrupted[train_idx], arrays["speed"][train_idx])

    assert norm_clean == norm_after
    assert norm_clean.noise_variance_for_snr(15.0) == pytest.approx(
        norm_clean.train_mean_power / (10.0 ** 1.5), rel=1e-12
    )
    assert norm_clean.mrt_rho_for_snr(10.0) == pytest.approx(
        10.0 / norm_clean.train_mean_power, rel=1e-12
    )

    # Round-trip complex <-> flat_real invertibility
    sample = arrays["H"][test_idx[:2], :4]  # [2, 4, 16, 8]
    flat = norm_clean.complex_to_flat_real(sample, normalize=True)
    assert flat.shape == (2, 4, 256)
    recovered = norm_clean.flat_real_to_complex(flat, num_subcarriers=16, num_antennas=8, denormalize=True)
    np.testing.assert_allclose(recovered.real, sample.real, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(recovered.imag, sample.imag, atol=1e-5, rtol=1e-5)


def test_sliding_window_dataset_zero_leakage_and_calibrated_noisy_history() -> None:
    assert SMOKE_NPZ.is_file(), f"Missing {SMOKE_NPZ}"
    assert (SMOKE_SPLITS_DIR / "splits.json").is_file(), f"Missing saved splits in {SMOKE_SPLITS_DIR}"

    arrays, _ = load_csi_npz(SMOKE_NPZ)
    manifest = load_split_manifest(SMOKE_SPLITS_DIR / "splits.json")
    normalizer = ChannelNormalizer.load_json(SMOKE_SPLITS_DIR / "normalizer.json")
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))

    train_ds = CSISequenceDataset.from_manifest(
        arrays, manifest, "train", normalizer, history_length=8, prediction_horizon=2, noisy_history=True, history_snr_db=15.0
    )
    val_ds = CSISequenceDataset.from_manifest(
        arrays, manifest, "val", normalizer, history_length=8, prediction_horizon=2, noisy_history=True, history_snr_db=15.0
    )
    test_ds = CSISequenceDataset.from_manifest(
        arrays, manifest, "test", normalizer, history_length=8, prediction_horizon=2, noisy_history=True, history_snr_db=15.0
    )

    # Disjoint trajectory IDs across all materialized windows
    _, _, _, tr_tids = train_ds.get_complex_windows()
    _, _, _, va_tids = val_ds.get_complex_windows()
    _, _, _, te_tids = test_ds.get_complex_windows()
    tr_set, va_set, te_set = set(tr_tids.tolist()), set(va_tids.tolist()), set(te_tids.tolist())
    assert tr_set.isdisjoint(va_set)
    assert tr_set.isdisjoint(te_set)
    assert va_set.isdisjoint(te_set)
    assert len(tr_set | va_set | te_set) == 200

    # Target labels must remain exact noiseless ground-truth future CSI
    item = test_ds[0]
    tid0 = int(item["trajectory_id"].item())
    t_end0 = int(item["t_end"].item())
    row0 = int(np.where(arrays["trajectory_id"] == tid0)[0][0])
    expected_target = arrays["H"][row0, t_end0 + 2]
    np.testing.assert_array_equal(item["csi_target_complex"].numpy(), expected_target)

    # Empirical noise variance on noisy history must match P_H / 10^(15/10)
    assert train_ds.h_obs_fixed is not None
    noise_empirical = train_ds.h_obs_fixed - train_ds.h_clean
    emp_var = float(np.mean(np.abs(noise_empirical.astype(np.complex128)) ** 2))
    expected_var = normalizer.noise_variance_for_snr(15.0)
    assert emp_var == pytest.approx(expected_var, rel=0.03)

    # Deterministic noise reproducibility across dataset instances
    test_ds_repeat = CSISequenceDataset.from_manifest(
        arrays, manifest, "test", normalizer, history_length=8, prediction_horizon=2, noisy_history=True, history_snr_db=15.0
    )
    assert test_ds.h_obs_fixed is not None and test_ds_repeat.h_obs_fixed is not None
    np.testing.assert_array_equal(test_ds.h_obs_fixed, test_ds_repeat.h_obs_fixed)
