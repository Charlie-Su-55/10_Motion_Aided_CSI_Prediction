"""Week 1 Go/No-Go tests: temporal correlation, causality, seed determinism, and split isolation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from motion_csi.channel.ofdm_adapter import cir_to_plan_ofdm_csi, load_csi_npz
from motion_csi.channel.sionna_cdl import (
    CDLChannelConfig,
    SionnaCDLGenerator,
    resolve_device,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_NPZ = REPO_ROOT / "data" / "cdl_smoke.npz"


def _load_validate_module():
    script_path = REPO_ROOT / "scripts" / "02_validate_sequences.py"
    spec = importlib.util.spec_from_file_location("validate_sequences", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cdl_generator() -> SionnaCDLGenerator:
    cfg = CDLChannelConfig(
        model="CDL-C",
        delay_spread_ns=300.0,
        carrier_frequency_hz=3.5e9,
        subcarrier_spacing_hz=30.0e3,
        num_bs_antennas=8,
        num_ue_antennas=1,
        num_subcarriers=16,
        subcarrier_stride=1,
        sampling_period_ms=1.0,
        trajectory_length=64,
        speeds_mps=(0.5, 1.0, 2.0, 4.0),
        normalize_ofdm_grid=False,
    )
    return SionnaCDLGenerator(cfg, device=resolve_device("auto"))


def test_generator_shapes_dtypes_and_velocity_consistency(cdl_generator: SionnaCDLGenerator) -> None:
    ds = cdl_generator.generate_dataset(num_trajectories=16, seed=123, batch_size=8)

    assert ds["H"].shape == (16, 64, 16, 8)
    assert ds["H"].dtype == np.complex64
    assert ds["velocity"].shape == (16, 64, 2)
    assert ds["velocity"].dtype == np.float32
    assert ds["speed"].shape == (16,)
    assert ds["speed"].dtype == np.float32
    assert ds["trajectory_id"].shape == (16,)
    assert ds["trajectory_id"].dtype == np.int64
    assert ds["scenario_id"].shape == (16,)
    assert ds["scenario_id"].dtype == np.int64
    assert np.all(ds["scenario_id"] == 2)  # CDL-C

    assert np.isfinite(ds["H"].real).all() and np.isfinite(ds["H"].imag).all()
    assert np.isfinite(ds["velocity"]).all()
    assert np.unique(ds["trajectory_id"]).size == 16

    # Level A constant velocity along T and norm equals scalar speed
    assert np.allclose(ds["velocity"], ds["velocity"][:, :1, :], atol=1e-7)
    vel_norm = np.linalg.norm(ds["velocity"][:, 0, :], axis=-1)
    assert np.allclose(vel_norm, ds["speed"], atol=1e-5)


def test_seed_reproducibility_and_trajectory_independence(cdl_generator: SionnaCDLGenerator) -> None:
    ds_a = cdl_generator.generate_dataset(num_trajectories=8, seed=77, batch_size=4)
    ds_b = cdl_generator.generate_dataset(num_trajectories=8, seed=77, batch_size=4)
    ds_c = cdl_generator.generate_dataset(num_trajectories=8, seed=78, batch_size=4)

    np.testing.assert_array_equal(ds_a["H"], ds_b["H"])
    np.testing.assert_array_equal(ds_a["velocity"], ds_b["velocity"])

    assert not np.allclose(ds_a["H"], ds_c["H"])

    # Every trajectory inside ds_a must be distinct
    val_mod = _load_validate_module()
    uniq = val_mod.check_trajectory_uniqueness(ds_a["H"])
    assert uniq["all_distinct"], f"Duplicate trajectories detected: {uniq}"


def test_ofdm_adapter_no_future_leakage(cdl_generator: SionnaCDLGenerator) -> None:
    """Verify normalize=False preserves strict temporal causality (zero future lookahead)."""
    vel_3d = np.array([[2.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float32)
    a_full, tau = cdl_generator.generate_cir_batch(vel_3d, seed=99)

    t_prefix = 16
    h_full_causal = cir_to_plan_ofdm_csi(
        a_full, tau, cdl_generator.frequencies, normalize=False
    )
    h_prefix_causal = cir_to_plan_ofdm_csi(
        a_full[..., :t_prefix], tau, cdl_generator.frequencies, normalize=False
    )
    torch.testing.assert_close(h_full_causal[:, :t_prefix], h_prefix_causal, atol=1e-6, rtol=1e-6)

    # Confirm Sionna's normalize=True DOES couple future steps into the prefix
    h_full_norm = cir_to_plan_ofdm_csi(
        a_full, tau, cdl_generator.frequencies, normalize=True
    )
    h_prefix_norm = cir_to_plan_ofdm_csi(
        a_full[..., :t_prefix], tau, cdl_generator.frequencies, normalize=True
    )
    max_diff_norm = float((h_full_norm[:, :t_prefix] - h_prefix_norm).abs().max().item())
    assert max_diff_norm > 1e-3, "Expected normalize=True to depend on future time steps."


def test_temporal_autocorrelation_continuity_and_speed_ordering(
    cdl_generator: SionnaCDLGenerator,
) -> None:
    val_mod = _load_validate_module()
    ds = cdl_generator.generate_dataset(num_trajectories=40, seed=42, batch_size=40)
    summary = val_mod.validate_dataset(ds, {"channel_config": cdl_generator.config.to_dict()}, max_lag=16)

    gates = summary["gates"]
    assert gates["schema_and_finite"]
    assert gates["trajectories_distinct"]
    assert gates["slowest_speed_lag1_gt_0.99"]
    assert gates["strict_speed_monotonic_lag4"], f"Per-speed lag-4 failed: {summary['per_speed']}"
    assert gates["strict_speed_monotonic_lag8"], f"Per-speed lag-8 failed: {summary['per_speed']}"
    assert gates["fastest_speed_initial_lag_decay"]
    assert gates["week1_go_no_go_passed"]


def test_smoke_dataset_artifact_and_trajectory_split_isolation() -> None:
    assert SMOKE_NPZ.is_file(), f"Missing Week 1 smoke dataset: {SMOKE_NPZ}"
    arrays, metadata = load_csi_npz(SMOKE_NPZ)

    assert arrays["H"].shape == (200, 64, 16, 8)
    assert arrays["H"].dtype == np.complex64
    assert arrays["velocity"].shape == (200, 64, 2)
    assert metadata.get("split") == "smoke"

    # Verify balanced 50 trajectories per speed across 0.5/1.0/2.0/4.0 m/s
    unique_speeds, counts = np.unique(arrays["speed"], return_counts=True)
    np.testing.assert_allclose(unique_speeds, np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32))
    assert list(counts) == [50, 50, 50, 50]

    # Run full Week 1 validation gate on saved smoke artifact
    val_mod = _load_validate_module()
    summary = val_mod.validate_dataset(arrays, metadata, max_lag=24)
    assert summary["gates"]["week1_go_no_go_passed"], f"Go/No-Go gates failed: {summary['gates']}"

    # Verify strict trajectory-ID split isolation (zero overlap across train/val/test)
    rng = np.random.default_rng(42)
    perm_ids = rng.permutation(arrays["trajectory_id"])
    train_ids = set(perm_ids[:140].tolist())
    val_ids = set(perm_ids[140:170].tolist())
    test_ids = set(perm_ids[170:].tolist())
    assert len(train_ids) == 140 and len(val_ids) == 30 and len(test_ids) == 30
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids | val_ids | test_ids) == 200
