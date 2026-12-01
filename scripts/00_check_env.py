"""Environment verification and Sionna 2.x CDL smoke check.

Checks Python, PyTorch CUDA availability on the local GPU, scientific packages,
and runs a minimal time-varying 8x1 MISO-OFDM CDL-C channel generation smoke test.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _get_nvidia_smi() -> str | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        return out.strip()
    except Exception:
        return None


def run_sionna_cdl_smoke(device_str: str) -> dict[str, Any]:
    import sionna
    import sionna.phy
    import torch
    from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
    from sionna.phy.channel.tr38901 import CDL, PanelArray

    # Configure Sionna device when supported
    if hasattr(sionna.phy, "config") and hasattr(sionna.phy.config, "device"):
        sionna.phy.config.device = device_str

    carrier_frequency = 3.5e9
    subcarrier_spacing = 30.0e3
    num_subcarriers = 16
    num_time_steps = 64
    sampling_frequency = 1000.0  # 1 ms sampling period
    batch_size = 2

    bs_array = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=8,
        polarization="single",
        polarization_type="V",
        antenna_pattern="38.901",
        carrier_frequency=carrier_frequency,
        device=device_str,
    )
    ut_array = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=carrier_frequency,
        device=device_str,
    )
    cdl = CDL(
        model="C",
        delay_spread=300e-9,
        carrier_frequency=carrier_frequency,
        ut_array=ut_array,
        bs_array=bs_array,
        direction="downlink",
        min_speed=2.0,
        max_speed=2.0,
        device=device_str,
    )

    a, tau = cdl(
        batch_size=batch_size,
        num_time_steps=num_time_steps,
        sampling_frequency=sampling_frequency,
    )
    frequencies = subcarrier_frequencies(num_subcarriers, subcarrier_spacing, device=device_str)
    h_freq = cir_to_ofdm_channel(frequencies, a, tau, normalize=True)

    # Expected shape: [batch, num_rx=1, num_rx_ant=1, num_tx=1, num_tx_ant=8, T=64, F=16]
    # Reorder to plan interface: [N_traj, T=64, F=16, Nt=8]
    h_traj = h_freq[:, 0, 0, 0, :, :, :].permute(0, 2, 3, 1).contiguous()
    h_traj = h_traj.to(torch.complex64)

    # Check lag-1 normalized temporal autocorrelation magnitude (bounded in [0, 1])
    h0 = h_traj[:, :-1]
    h1 = h_traj[:, 1:]
    num = torch.mean(h0 * torch.conj(h1))
    den = torch.sqrt(torch.mean(torch.abs(h0) ** 2) * torch.mean(torch.abs(h1) ** 2))
    lag1_corr = float((torch.abs(num) / (den + 1e-12)).item())

    return {
        "sionna_version": getattr(sionna, "__version__", "unknown"),
        "raw_h_freq_shape": list(h_freq.shape),
        "plan_h_traj_shape": list(h_traj.shape),
        "dtype": str(h_traj.dtype),
        "tensor_device": str(h_traj.device),
        "lag1_autocorr_mag": round(lag1_corr, 6),
        "has_nan": bool(torch.isnan(h_traj.real).any() or torch.isnan(h_traj.imag).any()),
    }


def collect_env_info() -> dict[str, Any]:
    import h5py
    import matplotlib
    import numpy as np
    import pandas as pd
    import scipy
    import torch
    import yaml

    cuda_available = bool(torch.cuda.is_available())
    device_str = "cuda:0" if cuda_available else "cpu"

    gpu_info: dict[str, Any] = {"cuda_available": cuda_available}
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        x = torch.randn(256, 256, device=device_str)
        y = x @ x.T
        torch.cuda.synchronize()
        gpu_info.update(
            {
                "device_name": props.name,
                "total_vram_gib": round(props.total_memory / (1024**3), 2),
                "torch_cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "matmul_check_norm": round(float(y.norm().item()), 4),
            }
        )

    sionna_smoke = run_sionna_cdl_smoke(device_str)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cwd": str(Path.cwd()),
        "nvidia_smi": _get_nvidia_smi(),
        "packages": {
            "torch": torch.__version__,
            "sionna": sionna_smoke["sionna_version"],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "pandas": pd.__version__,
            "pyyaml": yaml.__version__,
            "h5py": h5py.__version__,
        },
        "gpu": gpu_info,
        "sionna_cdl_smoke": sionna_smoke,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local GPU, PyTorch, and Sionna 2.x CDL environment.")
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional output path to save environment metadata JSON (e.g. results/env_check.json).",
    )
    args = parser.parse_args()

    info = collect_env_info()
    print(json.dumps(info, indent=2, ensure_ascii=False))

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved environment metadata to: {args.save_json}")

    if not info["gpu"]["cuda_available"]:
        print("\nWARNING: CUDA is not available; running on CPU.", file=sys.stderr)
        return 1
    if info["sionna_cdl_smoke"]["has_nan"]:
        print("\nERROR: NaN detected in Sionna CDL smoke output.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
