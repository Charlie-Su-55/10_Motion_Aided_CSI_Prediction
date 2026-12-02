"""OFDM frequency-domain adapter and NPZ dataset I/O for Sionna 2.x CIR tensors.

Maps Sionna PHY continuous-time CIR outputs ``(a, tau)`` into the unified
project CSI tensor interface:

    H: complex64 [N_trajectory, T, F, Nt]

Important causality invariant:
    By default, ``cir_to_plan_ofdm_csi`` calls ``cir_to_ofdm_channel`` with
    ``normalize=False``. Sionna's ``normalize=True`` divides an entire trajectory
    by its RMS energy across all ``T`` time steps, which couples future channel
    fading (``t > t_obs``) into past observations. Keeping ``normalize=False``
    preserves strict temporal causality; dataset standardization is performed
    strictly on the training split downstream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def build_subcarrier_frequencies(
    num_subcarriers: int,
    subcarrier_spacing_hz: float,
    subcarrier_stride: int = 1,
    device: str | None = None,
) -> torch.Tensor:
    """Compute equally spaced baseband OFDM subcarrier frequencies in Hz.

    When ``subcarrier_stride == 1``, returns ``num_subcarriers`` contiguous
    subcarriers centered around DC matching Sionna's ``subcarrier_frequencies``.
    When ``subcarrier_stride > 1``, constructs ``num_subcarriers * subcarrier_stride``
    baseband tones at ``subcarrier_spacing_hz`` and retains every
    ``subcarrier_stride``-th tone.
    """
    if num_subcarriers <= 0:
        raise ValueError(f"num_subcarriers must be positive, got {num_subcarriers}")
    if subcarrier_spacing_hz <= 0:
        raise ValueError(f"subcarrier_spacing_hz must be positive, got {subcarrier_spacing_hz}")
    if subcarrier_stride <= 0:
        raise ValueError(f"subcarrier_stride must be positive, got {subcarrier_stride}")

    from sionna.phy.channel import subcarrier_frequencies

    total_tones = num_subcarriers * subcarrier_stride
    all_freqs = subcarrier_frequencies(
        num_subcarriers=total_tones,
        subcarrier_spacing=float(subcarrier_spacing_hz),
        device=device,
    )
    selected = all_freqs[::subcarrier_stride].contiguous()
    if selected.numel() != num_subcarriers:
        raise RuntimeError(
            f"Expected {num_subcarriers} selected subcarriers, got {selected.numel()}."
        )
    return selected


def cir_to_plan_ofdm_csi(
    a: torch.Tensor,
    tau: torch.Tensor,
    frequencies: torch.Tensor,
    normalize: bool = False,
) -> torch.Tensor:
    """Convert Sionna CIR ``(a, tau)`` to ``complex64 [N, T, F, Nt]`` MISO-OFDM CSI.

    Parameters
    ----------
    a:
        Complex path coefficients with Sionna shape
        ``[B, num_rx=1, num_rx_ant=1, num_tx=1, num_tx_ant=Nt, num_paths, T]``.
    tau:
        Path delays in seconds with Sionna shape
        ``[B, num_rx=1, num_tx=1, num_paths]``.
    frequencies:
        Baseband subcarrier frequencies in Hz, shape ``[F]``.
    normalize:
        Passed to ``sionna.phy.channel.cir_to_ofdm_channel``. Defaults to
        ``False`` to avoid per-trajectory future-time-step energy leakage.

    Returns
    -------
    torch.Tensor
        Contiguous ``torch.complex64`` tensor of shape ``[B, T, F, Nt]``.
    """
    from sionna.phy.channel import cir_to_ofdm_channel

    if a.ndim != 7:
        raise ValueError(f"Expected 7D CIR tensor `a`, got shape {tuple(a.shape)}")
    if a.shape[1] != 1 or a.shape[2] != 1 or a.shape[3] != 1:
        raise ValueError(
            "Plan Level A expects single-user MISO downlink "
            f"(num_rx=1, num_rx_ant=1, num_tx=1), got a.shape={tuple(a.shape)}"
        )

    h_freq = cir_to_ofdm_channel(frequencies, a, tau, normalize=normalize)
    # Raw h_freq shape: [B, 1, 1, 1, Nt, T, F] -> [B, T, F, Nt]
    h_traj = h_freq[:, 0, 0, 0, :, :, :].permute(0, 2, 3, 1).contiguous()
    h_traj = h_traj.to(torch.complex64)

    if torch.isnan(h_traj.real).any() or torch.isnan(h_traj.imag).any():
        raise RuntimeError("NaN detected in OFDM frequency-domain CSI tensor.")
    if torch.isinf(h_traj.real).any() or torch.isinf(h_traj.imag).any():
        raise RuntimeError("Inf detected in OFDM frequency-domain CSI tensor.")

    return h_traj


def save_csi_npz(
    path: Path | str,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any] | None = None,
    compressed: bool = False,
) -> Path:
    """Save CSI dataset arrays and JSON metadata into a single ``.npz`` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = dict(arrays)
    if metadata is not None:
        payload["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False))

    saver = np.savez_compressed if compressed else np.savez
    saver(out_path, **payload)
    return out_path


def load_csi_npz(path: Path | str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load CSI dataset arrays and embedded JSON metadata from an ``.npz`` archive."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"CSI dataset file not found: {in_path}")

    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {}
    with np.load(in_path, allow_pickle=False) as data:
        for key in data.files:
            if key == "metadata_json":
                raw = data[key]
                text = raw.item() if raw.ndim == 0 else str(raw)
                metadata = json.loads(text)
            else:
                arrays[key] = data[key]
    return arrays, metadata
