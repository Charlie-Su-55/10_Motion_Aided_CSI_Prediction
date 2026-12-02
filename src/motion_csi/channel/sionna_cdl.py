"""Sionna 2.x PHY continuous-time CDL channel generator (Level A).

Generates time-varying single-user MISO-OFDM channel sequences using
``sionna.phy.channel.tr38901.CDL``. Every trajectory's ``T`` time steps are
synthesized inside a single continuous CIR realization with fixed 2D horizontal
velocity ``(vx, vy, 0)`` passed directly into ``CDL(ut_velocity=...)``.

This module is strictly for offline dataset generation. PyTorch model training
must only consume saved tensor archives and never invoke Sionna inside training
loops.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch

from motion_csi.channel.ofdm_adapter import (
    build_subcarrier_frequencies,
    cir_to_plan_ofdm_csi,
)

SCENARIO_ID_MAP: dict[str, int] = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
}


def normalize_cdl_model_name(model: str) -> str:
    """Normalize ``'CDL-C'`` or ``'C'`` into Sionna's single-letter CDL key."""
    cleaned = model.strip().upper()
    if cleaned.startswith("CDL-"):
        cleaned = cleaned[4:]
    if cleaned not in SCENARIO_ID_MAP:
        raise ValueError(
            f"Unsupported CDL model '{model}'. Expected one of A/B/C/D/E (or CDL-A..CDL-E)."
        )
    return cleaned


def resolve_device(device: str | None = None) -> str:
    """Resolve ``'auto'`` / ``None`` to ``'cuda:0'`` when available, else ``'cpu'``."""
    if device is None or device.strip().lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{device}', but CUDA is not available.")
    return device


@dataclass(frozen=True)
class CDLChannelConfig:
    """Configuration for Level A Sionna PHY time-varying CDL generation."""

    model: str = "CDL-C"
    delay_spread_ns: float = 300.0
    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30.0e3
    num_bs_antennas: int = 8
    num_ue_antennas: int = 1
    num_subcarriers: int = 16
    subcarrier_stride: int = 1
    sampling_period_ms: float = 1.0
    trajectory_length: int = 64
    speeds_mps: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    direction: str = "downlink"
    bs_antenna_pattern: str = "38.901"
    ut_antenna_pattern: str = "omni"
    normalize_delays: bool = True
    normalize_ofdm_grid: bool = False
    spec_version: str = "19.2"

    @property
    def cdl_letter(self) -> str:
        return normalize_cdl_model_name(self.model)

    @property
    def scenario_id(self) -> int:
        return SCENARIO_ID_MAP[self.cdl_letter]

    @property
    def delay_spread_s(self) -> float:
        return float(self.delay_spread_ns) * 1e-9

    @property
    def sampling_frequency_hz(self) -> float:
        return 1000.0 / float(self.sampling_period_ms)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["speeds_mps"] = list(self.speeds_mps)
        d["cdl_letter"] = self.cdl_letter
        d["scenario_id"] = self.scenario_id
        d["sampling_frequency_hz"] = self.sampling_frequency_hz
        return d

    @classmethod
    def from_yaml_dict(cls, raw: dict[str, Any]) -> CDLChannelConfig:
        ch = raw.get("channel", raw)
        speeds = ch.get("speeds_mps", (0.5, 1.0, 2.0, 4.0))
        return cls(
            model=str(ch.get("model", "CDL-C")),
            delay_spread_ns=float(ch.get("delay_spread_ns", 300.0)),
            carrier_frequency_hz=float(ch.get("carrier_frequency_hz", 3.5e9)),
            subcarrier_spacing_hz=float(ch.get("subcarrier_spacing_hz", 30.0e3)),
            num_bs_antennas=int(ch.get("num_bs_antennas", 8)),
            num_ue_antennas=int(ch.get("num_ue_antennas", 1)),
            num_subcarriers=int(ch.get("num_subcarriers", 16)),
            subcarrier_stride=int(ch.get("subcarrier_stride", 1)),
            sampling_period_ms=float(ch.get("sampling_period_ms", 1.0)),
            trajectory_length=int(ch.get("trajectory_length", 64)),
            speeds_mps=tuple(float(v) for v in speeds),
            direction=str(ch.get("direction", "downlink")),
            bs_antenna_pattern=str(ch.get("bs_antenna_pattern", "38.901")),
            ut_antenna_pattern=str(ch.get("ut_antenna_pattern", "omni")),
            normalize_delays=bool(ch.get("normalize_delays", True)),
            normalize_ofdm_grid=bool(ch.get("normalize_ofdm_grid", False)),
            spec_version=str(ch.get("spec_version", "19.2")),
        )


def sample_horizontal_velocities(
    speeds_mps: Sequence[float] | np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 2D horizontal velocity vectors ``[vx, vy, 0]`` with uniform heading.

    Parameters
    ----------
    speeds_mps:
        Scalar speed per trajectory in m/s, shape ``[N]``.
    seed:
        Deterministic RNG seed for horizontal azimuth heading ``theta ~ U[0, 2pi)``.

    Returns
    -------
    vel_3d:
        ``float32`` array of shape ``[N, 3]`` with ``vz == 0``.
    heading_rad:
        ``float32`` array of shape ``[N]`` in ``[0, 2*pi)``.
    """
    speeds = np.asarray(speeds_mps, dtype=np.float64)
    if speeds.ndim != 1 or speeds.size == 0:
        raise ValueError(f"speeds_mps must be a non-empty 1D sequence, got shape {speeds.shape}")
    if np.any(speeds < 0.0):
        raise ValueError("All speeds_mps must be non-negative.")

    rng = np.random.default_rng(int(seed))
    heading = rng.uniform(0.0, 2.0 * math.pi, size=speeds.shape[0])
    vx = speeds * np.cos(heading)
    vy = speeds * np.sin(heading)
    vz = np.zeros_like(speeds)
    vel_3d = np.stack([vx, vy, vz], axis=-1).astype(np.float32)
    return vel_3d, heading.astype(np.float32)


def assign_balanced_speeds(
    num_trajectories: int,
    speeds_mps: Sequence[float],
) -> np.ndarray:
    """Assign speeds in balanced round-robin order across ``num_trajectories``."""
    if num_trajectories <= 0:
        raise ValueError(f"num_trajectories must be positive, got {num_trajectories}")
    speed_list = [float(v) for v in speeds_mps]
    if not speed_list:
        raise ValueError("speeds_mps must contain at least one speed.")
    indices = np.arange(num_trajectories, dtype=np.int64) % len(speed_list)
    return np.asarray([speed_list[i] for i in indices], dtype=np.float32)


def _derive_batch_seed(base_seed: int, batch_index: int) -> int:
    """Derive a positive 31-bit deterministic integer seed for a batch."""
    seq = np.random.SeedSequence([int(base_seed) & 0x7FFFFFFF, int(batch_index)])
    return int(seq.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


class SionnaCDLGenerator:
    """Offline continuous-time CDL-to-OFDM sequence generator backed by Sionna 2.x."""

    def __init__(self, config: CDLChannelConfig, device: str | None = None) -> None:
        if config.num_ue_antennas != 1:
            raise ValueError(
                f"Level A MISO-OFDM expects num_ue_antennas=1, got {config.num_ue_antennas}"
            )
        if config.direction != "downlink":
            raise ValueError(f"Level A MISO-OFDM expects direction='downlink', got {config.direction}")

        self.config = config
        self.device = resolve_device(device)

        import sionna.phy
        from sionna.phy.channel.tr38901 import PanelArray

        if hasattr(sionna.phy, "config") and hasattr(sionna.phy.config, "device"):
            sionna.phy.config.device = self.device

        self.bs_array = PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=config.num_bs_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern=config.bs_antenna_pattern,
            carrier_frequency=config.carrier_frequency_hz,
            device=self.device,
        )
        self.ut_array = PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=config.num_ue_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern=config.ut_antenna_pattern,
            carrier_frequency=config.carrier_frequency_hz,
            device=self.device,
        )
        self.frequencies = build_subcarrier_frequencies(
            num_subcarriers=config.num_subcarriers,
            subcarrier_spacing_hz=config.subcarrier_spacing_hz,
            subcarrier_stride=config.subcarrier_stride,
            device=self.device,
        )

    @torch.no_grad()
    def generate_cir_batch(
        self,
        velocities_3d: np.ndarray | torch.Tensor,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate a continuous-time CIR batch ``(a, tau)`` for given 3D UT velocities.

        Each row ``b`` in ``velocities_3d`` defines the fixed 3D velocity vector
        ``[vx, vy, vz]`` (m/s) used for all ``T`` time steps of trajectory ``b``.
        """
        import sionna.phy
        from sionna.phy.channel.tr38901 import CDL

        vel_tensor = torch.as_tensor(velocities_3d, dtype=torch.float32, device=self.device)
        if vel_tensor.ndim != 2 or vel_tensor.shape[1] != 3:
            raise ValueError(
                f"velocities_3d must have shape [batch_size, 3], got {tuple(vel_tensor.shape)}"
            )
        batch_size = int(vel_tensor.shape[0])

        sionna.phy.config.seed = int(seed)
        cdl = CDL(
            model=self.config.cdl_letter,
            delay_spread=self.config.delay_spread_s,
            carrier_frequency=self.config.carrier_frequency_hz,
            ut_array=self.ut_array,
            bs_array=self.bs_array,
            direction=self.config.direction,
            ut_velocity=vel_tensor,
            normalize_delays=self.config.normalize_delays,
            device=self.device,
            spec_version=self.config.spec_version,
        )
        a, tau = cdl(
            batch_size=batch_size,
            num_time_steps=self.config.trajectory_length,
            sampling_frequency=self.config.sampling_frequency_hz,
        )
        return a, tau

    @torch.no_grad()
    def generate_ofdm_batch(
        self,
        velocities_3d: np.ndarray | torch.Tensor,
        seed: int,
    ) -> torch.Tensor:
        """Generate OFDM frequency-domain CSI ``complex64 [B, T, F, Nt]`` for a batch."""
        a, tau = self.generate_cir_batch(velocities_3d=velocities_3d, seed=seed)
        return cir_to_plan_ofdm_csi(
            a=a,
            tau=tau,
            frequencies=self.frequencies,
            normalize=self.config.normalize_ofdm_grid,
        )

    def generate_dataset(
        self,
        num_trajectories: int,
        seed: int = 42,
        speeds_mps: Sequence[float] | None = None,
        batch_size: int = 64,
    ) -> dict[str, np.ndarray]:
        """Generate an offline dataset of ``num_trajectories`` continuous CDL trajectories.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary adhering to the Plan Section 2.2 tensor interface:
            - ``H``: ``complex64 [N, T, F, Nt]``
            - ``velocity``: ``float32 [N, T, 2]`` (``vx, vy`` in m/s, constant across ``T``)
            - ``speed``: ``float32 [N]`` (scalar speed in m/s)
            - ``heading_rad``: ``float32 [N]`` (horizontal heading in radians)
            - ``trajectory_id``: ``int64 [N]``
            - ``scenario_id``: ``int64 [N]``
            - ``subcarrier_frequencies_hz``: ``float32 [F]``
            - ``timestamps_ms``: ``float32 [T]``
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        target_speeds = self.config.speeds_mps if speeds_mps is None else speeds_mps
        speed_per_traj = assign_balanced_speeds(num_trajectories, target_speeds)
        vel_3d, heading_rad = sample_horizontal_velocities(speed_per_traj, seed=seed)

        T = self.config.trajectory_length
        F = self.config.num_subcarriers
        Nt = self.config.num_bs_antennas

        h_all = np.empty((num_trajectories, T, F, Nt), dtype=np.complex64)

        for batch_idx, start in enumerate(range(0, num_trajectories, batch_size)):
            end = min(start + batch_size, num_trajectories)
            batch_seed = _derive_batch_seed(seed, batch_idx)
            h_batch = self.generate_ofdm_batch(vel_3d[start:end], seed=batch_seed)
            h_all[start:end] = h_batch.detach().cpu().numpy().astype(np.complex64, copy=False)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

        # Constant 2D horizontal velocity across T time steps for Level A
        vel_2d = np.broadcast_to(
            vel_3d[:, None, :2],
            (num_trajectories, T, 2),
        ).astype(np.float32, copy=True)

        trajectory_id = np.arange(num_trajectories, dtype=np.int64)
        scenario_id = np.full(num_trajectories, self.config.scenario_id, dtype=np.int64)
        freqs_hz = self.frequencies.detach().cpu().numpy().astype(np.float32, copy=True)
        timestamps_ms = (
            np.arange(T, dtype=np.float32) * float(self.config.sampling_period_ms)
        )

        return {
            "H": h_all,
            "velocity": vel_2d,
            "speed": speed_per_traj.astype(np.float32, copy=False),
            "heading_rad": heading_rad.astype(np.float32, copy=False),
            "trajectory_id": trajectory_id,
            "scenario_id": scenario_id,
            "subcarrier_frequencies_hz": freqs_hz,
            "timestamps_ms": timestamps_ms,
        }
