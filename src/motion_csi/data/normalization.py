"""Training-split-only normalization and power calibration for CSI & motion.

All statistics—including the mean channel element power ``P_H = E_train[|h|^2]``
used to calibrate both noisy-history AWGN variance and MRT beamforming ``rho``—
are computed exclusively on the training trajectories to prevent any validation
or test leakage.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ChannelNormalizer:
    """Training-only standardization parameters and reference channel power ``P_H``."""

    mean_real: float
    std_real: float
    mean_imag: float
    std_imag: float
    train_mean_power: float  # P_H = E_train[|h|^2]
    speed_mean: float
    speed_std: float
    num_train_trajectories: int

    @classmethod
    def fit(
        cls,
        h_train: np.ndarray,
        speed_train: np.ndarray,
        eps: float = 1e-8,
    ) -> ChannelNormalizer:
        """Fit statistics strictly on training-split trajectories."""
        h = np.asarray(h_train, dtype=np.complex128)
        if h.ndim != 4 or h.shape[0] == 0:
            raise ValueError(f"Expected 4D non-empty h_train [N_tr, T, F, Nt], got {h.shape}")
        spd = np.asarray(speed_train, dtype=np.float64)
        if spd.ndim != 1 or spd.shape[0] != h.shape[0]:
            raise ValueError(
                f"speed_train must have shape [{h.shape[0]}], got {spd.shape}"
            )

        mean_real = float(np.mean(h.real))
        std_real = float(max(np.std(h.real), eps))
        mean_imag = float(np.mean(h.imag))
        std_imag = float(max(np.std(h.imag), eps))
        train_mean_power = float(np.mean(np.abs(h) ** 2))
        if train_mean_power <= 0.0 or not math.isfinite(train_mean_power):
            raise ValueError(f"Invalid train_mean_power: {train_mean_power}")

        speed_mean = float(np.mean(spd))
        speed_std = float(np.std(spd))
        if speed_std < eps:
            speed_std = 1.0

        return cls(
            mean_real=mean_real,
            std_real=std_real,
            mean_imag=mean_imag,
            std_imag=std_imag,
            train_mean_power=train_mean_power,
            speed_mean=speed_mean,
            speed_std=speed_std,
            num_train_trajectories=int(h.shape[0]),
        )

    def normalize_complex(self, h: np.ndarray) -> np.ndarray:
        """Standardize complex CSI using training-split real/imag mean and std."""
        h_c = np.asarray(h, dtype=np.complex64)
        re = (h_c.real - self.mean_real) / self.std_real
        im = (h_c.imag - self.mean_imag) / self.std_imag
        return (re + 1j * im).astype(np.complex64)

    def denormalize_complex(self, h_norm: np.ndarray) -> np.ndarray:
        """Inverse-transform standardized complex CSI back to physical scale."""
        h_c = np.asarray(h_norm, dtype=np.complex64)
        re = h_c.real * self.std_real + self.mean_real
        im = h_c.imag * self.std_imag + self.mean_imag
        return (re + 1j * im).astype(np.complex64)

    def complex_to_flat_real(self, h: np.ndarray, normalize: bool = True) -> np.ndarray:
        """Convert complex ``[..., F, Nt]`` to real-imag flattened ``[..., 2*F*Nt]``."""
        arr = self.normalize_complex(h) if normalize else np.asarray(h, dtype=np.complex64)
        prefix = arr.shape[:-2]
        re = arr.real.reshape(*prefix, -1)
        im = arr.imag.reshape(*prefix, -1)
        return np.concatenate([re, im], axis=-1).astype(np.float32)

    def flat_real_to_complex(
        self,
        x: np.ndarray | torch.Tensor,
        num_subcarriers: int,
        num_antennas: int,
        denormalize: bool = True,
    ) -> np.ndarray:
        """Convert flattened ``[..., 2*F*Nt]`` back to complex ``[..., F, Nt]``."""
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x, dtype=np.float32)
        half = num_subcarriers * num_antennas
        if x_np.shape[-1] != 2 * half:
            raise ValueError(
                f"Expected last dimension {2 * half}, got {x_np.shape[-1]}."
            )
        prefix = x_np.shape[:-1]
        re = x_np[..., :half].reshape(*prefix, num_subcarriers, num_antennas)
        im = x_np[..., half:].reshape(*prefix, num_subcarriers, num_antennas)
        h_c = (re + 1j * im).astype(np.complex64)
        return self.denormalize_complex(h_c) if denormalize else h_c

    def normalize_speed(self, speed: np.ndarray | float) -> np.ndarray | float:
        """Standardize scalar speed using training-split speed mean/std."""
        return (speed - self.speed_mean) / self.speed_std

    def noise_variance_for_snr(self, snr_db: float) -> float:
        """Complex AWGN variance ``sigma_w^2 = P_H / 10^(snr_db/10)`` calibrated by ``P_H``."""
        snr_lin = 10.0 ** (float(snr_db) / 10.0)
        return float(self.train_mean_power / snr_lin)

    def mrt_rho_for_snr(self, snr_db: float) -> float:
        """Transmit SNR scaling ``rho = 10^(snr_db/10) / P_H`` calibrated by ``P_H``.

        With this calibration, a single-antenna (SISO) channel has average
        received SNR ``E[rho * |h|^2] = 10^(snr_db/10)``, and an ``Nt``-antenna
        oracle MRT link achieves average SNR ``Nt * 10^(snr_db/10)``.
        """
        snr_lin = 10.0 ** (float(snr_db) / 10.0)
        return float(snr_lin / self.train_mean_power)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChannelNormalizer:
        return cls(
            mean_real=float(raw["mean_real"]),
            std_real=float(raw["std_real"]),
            mean_imag=float(raw["mean_imag"]),
            std_imag=float(raw["std_imag"]),
            train_mean_power=float(raw["train_mean_power"]),
            speed_mean=float(raw["speed_mean"]),
            speed_std=float(raw["speed_std"]),
            num_train_trajectories=int(raw["num_train_trajectories"]),
        )

    def save_json(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_json(cls, path: Path | str) -> ChannelNormalizer:
        in_path = Path(path)
        return cls.from_dict(json.loads(in_path.read_text(encoding="utf-8")))


def add_complex_awgn(
    h_clean: np.ndarray,
    noise_variance: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add circular complex AWGN ``CN(0, noise_variance)`` to ``h_clean``."""
    if noise_variance < 0.0:
        raise ValueError(f"noise_variance must be non-negative, got {noise_variance}")
    if noise_variance == 0.0:
        return np.asarray(h_clean, dtype=np.complex64).copy()
    std_per_comp = math.sqrt(0.5 * float(noise_variance))
    noise_re = rng.normal(0.0, std_per_comp, size=h_clean.shape)
    noise_im = rng.normal(0.0, std_per_comp, size=h_clean.shape)
    noisy = np.asarray(h_clean, dtype=np.complex128) + (noise_re + 1j * noise_im)
    return noisy.astype(np.complex64)
