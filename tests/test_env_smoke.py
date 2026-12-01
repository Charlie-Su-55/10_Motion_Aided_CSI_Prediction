"""Minimal environment and Sionna 2.x CDL smoke tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


def _load_check_env_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "00_check_env.py"
    spec = importlib.util.spec_from_file_location("check_env", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cuda_available() -> None:
    assert torch.cuda.is_available(), "Expected local NVIDIA CUDA GPU to be available."


def test_sionna_cdl_smoke_shape_and_continuity() -> None:
    mod = _load_check_env_module()
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = mod.run_sionna_cdl_smoke(device_str)
    assert res["plan_h_traj_shape"] == [2, 64, 16, 8]
    assert res["dtype"] == "torch.complex64"
    assert not res["has_nan"]
    # At 3.5 GHz, v=2.0 m/s, f_D ~= 23.3 Hz, dt=1 ms => J0(2*pi*f_D*dt) ~= 0.995
    assert 0.8 < res["lag1_autocorr_mag"] <= 1.0 + 1e-6, (
        f"Unexpected lag-1 correlation: {res['lag1_autocorr_mag']}"
    )
