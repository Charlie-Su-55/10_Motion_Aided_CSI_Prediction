"""On-demand sliding-window dataset for trajectory-isolated CSI prediction.

Slices ``(H[t-L+1:t+1], motion[t-L+1:t+1]) -> H[t+p]`` dynamically without
materializing duplicated overlapping windows to disk. Supports oracle-history
and ``P_H``-calibrated noisy-history observation modes while keeping future
target labels strictly noiseless.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from motion_csi.data.normalization import ChannelNormalizer, add_complex_awgn
from motion_csi.data.splits import SplitManifest


def build_noisy_trajectories(
    h_clean: np.ndarray,
    trajectory_ids: np.ndarray,
    noise_variance: float,
    noise_seed: int,
) -> np.ndarray:
    """Generate deterministic per-trajectory circular AWGN observations.

    Seeding each trajectory independently from ``(noise_seed, trajectory_id)``
    guarantees that every baseline and learned model evaluates on identical
    noisy history realizations regardless of split ordering or batching.
    """
    h = np.asarray(h_clean, dtype=np.complex64)
    if noise_variance == 0.0:
        return h.copy()

    out = np.empty_like(h, dtype=np.complex64)
    for local_i, tid in enumerate(trajectory_ids):
        seq = np.random.SeedSequence([int(noise_seed) & 0x7FFFFFFF, int(tid)])
        rng = np.random.default_rng(seq)
        out[local_i] = add_complex_awgn(h[local_i], noise_variance=noise_variance, rng=rng)
    return out


class CSISequenceDataset(Dataset):
    """On-demand sliding-window PyTorch Dataset for a single trajectory split."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        normalizer: ChannelNormalizer,
        *,
        history_length: int = 8,
        prediction_horizon: int = 1,
        noisy_history: bool = False,
        history_snr_db: float | None = 15.0,
        deterministic_noise: bool = True,
        noise_seed: int = 12345,
        return_normalized: bool = True,
    ) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError(f"Split indices must be non-empty 1D array, got shape {idx.shape}")

        self.h_clean = np.asarray(arrays["H"][idx], dtype=np.complex64)
        self.velocity = np.asarray(arrays["velocity"][idx], dtype=np.float32)
        if "speed" in arrays:
            self.speed = np.asarray(arrays["speed"][idx], dtype=np.float32)
        else:
            self.speed = np.linalg.norm(self.velocity[:, 0, :], axis=-1).astype(np.float32)
        self.trajectory_ids = np.asarray(arrays["trajectory_id"][idx], dtype=np.int64)
        self.scenario_ids = np.asarray(arrays["scenario_id"][idx], dtype=np.int64)

        self.normalizer = normalizer
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.noisy_history = bool(noisy_history)
        self.history_snr_db = None if history_snr_db is None else float(history_snr_db)
        self.deterministic_noise = bool(deterministic_noise)
        self.noise_seed = int(noise_seed)
        self.return_normalized = bool(return_normalized)

        N, T, F, Nt = self.h_clean.shape
        if self.history_length < 1:
            raise ValueError(f"history_length must be >= 1, got {self.history_length}")
        if self.prediction_horizon < 1:
            raise ValueError(f"prediction_horizon must be >= 1, got {self.prediction_horizon}")
        self.num_windows_per_traj = T - self.history_length - self.prediction_horizon + 1
        if self.num_windows_per_traj <= 0:
            raise ValueError(
                f"Trajectory length T={T} too short for L={self.history_length}, p={self.prediction_horizon}."
            )
        self.num_trajectories = N
        self.trajectory_length = T
        self.num_subcarriers = F
        self.num_antennas = Nt

        self.noise_variance = 0.0
        self.h_obs_fixed: np.ndarray | None = None
        if self.noisy_history:
            if self.history_snr_db is None:
                raise ValueError("history_snr_db must be set when noisy_history=True.")
            self.noise_variance = normalizer.noise_variance_for_snr(self.history_snr_db)
            if self.deterministic_noise:
                self.h_obs_fixed = build_noisy_trajectories(
                    self.h_clean,
                    self.trajectory_ids,
                    noise_variance=self.noise_variance,
                    noise_seed=self.noise_seed,
                )

    @classmethod
    def from_manifest(
        cls,
        arrays: dict[str, np.ndarray],
        manifest: SplitManifest,
        split: str,
        normalizer: ChannelNormalizer,
        **kwargs: Any,
    ) -> CSISequenceDataset:
        return cls(arrays, manifest.indices_for(split), normalizer, **kwargs)

    def __len__(self) -> int:
        return self.num_trajectories * self.num_windows_per_traj

    def _window_coords(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index {index} out of bounds for length {len(self)}.")
        traj_local = index // self.num_windows_per_traj
        win_offset = index % self.num_windows_per_traj
        t_end = self.history_length - 1 + win_offset
        return traj_local, t_end

    def get_complex_windows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract all ``(H_hist_obs, H_target_clean, speed, trajectory_id)`` windows.

        Intended for classical closed-form baselines (Last CSI, AR(2)) and
        batch evaluation on moderate-sized splits.
        """
        h_source = self.h_obs_fixed if self.h_obs_fixed is not None else self.h_clean
        if self.noisy_history and self.h_obs_fixed is None:
            h_source = build_noisy_trajectories(
                self.h_clean,
                self.trajectory_ids,
                noise_variance=self.noise_variance,
                noise_seed=self.noise_seed,
            )

        N = self.num_trajectories
        W = self.num_windows_per_traj
        L = self.history_length
        p = self.prediction_horizon
        F = self.num_subcarriers
        Nt = self.num_antennas

        h_hist = np.empty((N * W, L, F, Nt), dtype=np.complex64)
        h_target = np.empty((N * W, F, Nt), dtype=np.complex64)
        speeds = np.repeat(self.speed, W)
        tids = np.repeat(self.trajectory_ids, W)

        for w in range(W):
            t_start = w
            t_end = w + L - 1
            h_hist[w::W] = h_source[:, t_start : t_end + 1]
            h_target[w::W] = self.h_clean[:, t_end + p]

        return h_hist, h_target, speeds, tids

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        traj_local, t_end = self._window_coords(index)
        t_start = t_end - self.history_length + 1
        t_target = t_end + self.prediction_horizon

        if self.noisy_history:
            if self.h_obs_fixed is not None:
                hist_c = self.h_obs_fixed[traj_local, t_start : t_end + 1]
            else:
                std_comp = math.sqrt(0.5 * self.noise_variance)
                clean_slice = self.h_clean[traj_local, t_start : t_end + 1]
                noise = (
                    np.random.normal(0.0, std_comp, size=clean_slice.shape)
                    + 1j * np.random.normal(0.0, std_comp, size=clean_slice.shape)
                ).astype(np.complex64)
                hist_c = clean_slice + noise
        else:
            hist_c = self.h_clean[traj_local, t_start : t_end + 1]

        target_c = self.h_clean[traj_local, t_target]

        hist_flat = self.normalizer.complex_to_flat_real(
            hist_c, normalize=self.return_normalized
        )
        target_flat = self.normalizer.complex_to_flat_real(
            target_c, normalize=self.return_normalized
        )
        speed_val = float(self.speed[traj_local])
        speed_norm = float(self.normalizer.normalize_speed(speed_val))

        return {
            "csi_hist": torch.from_numpy(hist_flat),  # [L, 2*F*Nt]
            "csi_target": torch.from_numpy(target_flat),  # [2*F*Nt]
            "csi_target_complex": torch.from_numpy(target_c.copy()),  # [F, Nt] clean physical scale
            "speed": torch.tensor(speed_val, dtype=torch.float32),
            "speed_norm": torch.tensor(speed_norm, dtype=torch.float32),
            "velocity_hist": torch.from_numpy(self.velocity[traj_local, t_start : t_end + 1].copy()),
            "trajectory_id": torch.tensor(int(self.trajectory_ids[traj_local]), dtype=torch.int64),
            "t_end": torch.tensor(int(t_end), dtype=torch.int64),
        }
