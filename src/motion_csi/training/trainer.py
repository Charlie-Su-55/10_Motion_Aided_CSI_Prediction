"""Reproducible PyTorch training loop with vectorized GPU window slicing.

Keeps only the split trajectories ``[N_split, T, 2*F*Nt]`` in memory (never
pre-materializing duplicated sliding windows) and slices mini-batches via
vectorized tensor indexing for high RTX 4060 throughput.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from motion_csi.data.dataset import build_noisy_trajectories
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.models.gru import count_trainable_parameters
from motion_csi.training.losses import DifferentiableDenormalizer, SampleNMSELoss


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and data/training settings for one model run."""

    model_name: str = "csi_gru"
    seed: int = 42
    device: str = "cuda"
    history_length: int = 8
    prediction_horizon: int = 1
    noisy_history: bool = True
    history_snr_db: float = 15.0
    fresh_train_noise: bool = True
    noise_seed: int = 12345
    batch_size: int = 64
    max_epochs: int = 50
    early_stopping_patience: int = 8
    learning_rate: float = 1.0e-3
    min_lr: float = 1.0e-5
    lr_scheduler: str = "cosine"
    weight_decay: float = 1.0e-4
    grad_clip_norm: float = 1.0
    loss_eps: float = 1.0e-8
    use_tensorboard: bool = True


class VectorizedTrajectorySplit:
    """GPU/CPU-resident split buffer supporting zero-copy sliding-window batches.

    Stores only ``[N_split, T, 2*F*Nt]`` (no duplicated overlapping windows).
    Validation and test splits use deterministic per-trajectory noise from
    ``build_noisy_trajectories`` so all baselines and neural models share the
    exact same noisy observations.
    """

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        normalizer: ChannelNormalizer,
        *,
        history_length: int,
        prediction_horizon: int,
        noisy_history: bool,
        history_snr_db: float | None,
        deterministic_noise: bool,
        noise_seed: int,
        device: torch.device,
    ) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        h_clean = np.asarray(arrays["H"][idx], dtype=np.complex64)  # [N, T, F, Nt]
        tids = np.asarray(arrays["trajectory_id"][idx], dtype=np.int64)
        if "speed" in arrays:
            speeds = np.asarray(arrays["speed"][idx], dtype=np.float32)
        else:
            speeds = np.linalg.norm(arrays["velocity"][idx, 0, :], axis=-1).astype(np.float32)

        N, T, F, Nt = h_clean.shape
        self.num_trajectories = N
        self.trajectory_length = T
        self.num_subcarriers = F
        self.num_antennas = Nt
        self.half_dim = F * Nt
        self.input_dim = 2 * F * Nt
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.num_windows_per_traj = T - self.history_length - self.prediction_horizon + 1
        if self.num_windows_per_traj <= 0:
            raise ValueError(f"T={T} too short for L={history_length}, p={prediction_horizon}.")
        self.total_windows = N * self.num_windows_per_traj
        self.device = device
        self.noisy_history = bool(noisy_history)
        self.deterministic_noise = bool(deterministic_noise)

        # Clean targets in physical flat real/imag space [N, T, 2*F*Nt]
        clean_phys_flat = normalizer.complex_to_flat_real(h_clean, normalize=False)
        self.h_clean_phys = torch.from_numpy(clean_phys_flat).to(device)

        # Clean inputs in normalized flat real/imag space [N, T, 2*F*Nt]
        clean_norm_flat = normalizer.complex_to_flat_real(h_clean, normalize=True)
        self.h_clean_norm = torch.from_numpy(clean_norm_flat).to(device)

        # Speed arrays
        self.speeds_np = speeds
        self.trajectory_ids_np = tids
        speeds_norm = normalizer.normalize_speed(speeds).astype(np.float32)
        self.speeds_norm = torch.from_numpy(speeds_norm).to(device)

        # Observation source (either fixed deterministic noisy tensor or on-the-fly Gaussian noise)
        self.h_obs_norm_fixed: torch.Tensor | None = None
        self.noise_std_norm_vec: torch.Tensor | None = None

        if self.noisy_history:
            if history_snr_db is None:
                raise ValueError("history_snr_db is required when noisy_history=True.")
            noise_var = normalizer.noise_variance_for_snr(history_snr_db)
            if self.deterministic_noise:
                h_noisy = build_noisy_trajectories(
                    h_clean, tids, noise_variance=noise_var, noise_seed=noise_seed
                )
                noisy_norm_flat = normalizer.complex_to_flat_real(h_noisy, normalize=True)
                self.h_obs_norm_fixed = torch.from_numpy(noisy_norm_flat).to(device)
            else:
                std_comp = math.sqrt(0.5 * noise_var)
                std_re = float(std_comp / normalizer.std_real)
                std_im = float(std_comp / normalizer.std_imag)
                vec = np.empty((self.input_dim,), dtype=np.float32)
                vec[: self.half_dim] = std_re
                vec[self.half_dim :] = std_im
                self.noise_std_norm_vec = torch.from_numpy(vec).to(device).view(1, 1, self.input_dim)

        # Precompute [L] relative time offsets on device
        self._l_offsets = torch.arange(self.history_length, dtype=torch.long, device=device)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None = None,
    ):
        """Yield ``(hist_norm [B, L, D], target_phys [B, D], speed_norm [B])``."""
        if shuffle:
            perm = torch.randperm(self.total_windows, generator=generator, device="cpu").to(self.device)
        else:
            perm = torch.arange(self.total_windows, dtype=torch.long, device=self.device)

        W = self.num_windows_per_traj
        L = self.history_length
        p = self.prediction_horizon
        obs_source = self.h_obs_norm_fixed if self.h_obs_norm_fixed is not None else self.h_clean_norm
        noise_std_vec = self.noise_std_norm_vec if (self.noisy_history and self.h_obs_norm_fixed is None) else None

        # Precompute trajectory and window coordinates once per epoch to minimize CUDA kernel dispatch
        traj_all = torch.div(perm, W, rounding_mode="floor")
        win_all = perm - traj_all * W

        for start in range(0, self.total_windows, batch_size):
            end = start + batch_size
            traj_i = traj_all[start:end]  # [B]
            win_i = win_all[start:end]  # [B]
            t_hist = win_i.unsqueeze(1) + self._l_offsets.unsqueeze(0)  # [B, L]
            t_target = win_i + (L - 1 + p)  # [B]

            hist_batch = obs_source[traj_i.unsqueeze(1), t_hist]  # [B, L, D]
            if noise_std_vec is not None:
                hist_batch = hist_batch + torch.randn_like(hist_batch) * noise_std_vec

            target_batch = self.h_clean_phys[traj_i, t_target]  # [B, D]
            speed_batch = self.speeds_norm[traj_i]  # [B]
            yield hist_batch, target_batch, speed_batch


def perturb_speeds_relative(
    speeds_mps: np.ndarray,
    *,
    mode: str,
    rel_level: float,
    seed: int,
) -> np.ndarray:
    """Apply relative sensor telemetry error to scalar speeds, clipped to ``>= 0``.

    Parameters
    ----------
    speeds_mps:
        True scalar speeds in m/s, shape ``[N]``.
    mode:
        ``'none'``, ``'uniform'`` (``U[-rel_level, +rel_level]``), or
        ``'gaussian'`` (``N(0, rel_level^2)``).
    rel_level:
        Relative error magnitude (e.g., ``0.10``, ``0.20``, ``0.30``).
    seed:
        Deterministic RNG seed.
    """
    spd = np.asarray(speeds_mps, dtype=np.float64)
    if mode == "none" or rel_level == 0.0:
        return spd.astype(np.float32)
    if rel_level < 0.0:
        raise ValueError(f"rel_level must be non-negative, got {rel_level}")
    rng = np.random.default_rng(int(seed))
    if mode == "uniform":
        eps = rng.uniform(-rel_level, rel_level, size=spd.shape)
    elif mode == "gaussian":
        eps = rng.normal(0.0, rel_level, size=spd.shape)
    else:
        raise ValueError(f"Unsupported speed noise mode '{mode}'. Use 'none', 'uniform', or 'gaussian'.")
    return np.clip(spd * (1.0 + eps), 0.0, None).astype(np.float32)


@torch.no_grad()
def predict_split_complex(
    model: nn.Module,
    split_buf: VectorizedTrajectorySplit,
    denorm: DifferentiableDenormalizer,
    batch_size: int = 256,
    shuffle_speed_seed: int | None = None,
    speed_noise_mode: str = "none",
    speed_noise_rel: float = 0.0,
    speed_noise_seed: int = 999,
    normalizer: ChannelNormalizer | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference on a split and return physical complex ``(H_pred, H_true, speeds)``.

    Supports both cross-trajectory ``shuffle_speed_seed`` (motion-shuffle
    ablation) and relative speed telemetry corruption (``speed_noise_mode`` in
    ``{'uniform', 'gaussian'}``, clipped to ``>= 0`` and re-standardized via
    ``normalizer``). Always returns the true uncorrupted ``speeds`` array for
    per-speed evaluation grouping.
    """
    model.eval()
    F = split_buf.num_subcarriers
    Nt = split_buf.num_antennas
    half = F * Nt
    total = split_buf.total_windows

    orig_speeds_norm = split_buf.speeds_norm
    if shuffle_speed_seed is not None and speed_noise_mode != "none":
        raise ValueError("Cannot combine shuffle_speed_seed with speed_noise_mode simultaneously.")

    if shuffle_speed_seed is not None:
        rng = np.random.default_rng(int(shuffle_speed_seed))
        perm = rng.permutation(split_buf.num_trajectories)
        if split_buf.num_trajectories > 1 and np.all(perm == np.arange(split_buf.num_trajectories)):
            perm = np.roll(perm, 1)
        perm_t = torch.from_numpy(perm).to(device=orig_speeds_norm.device, dtype=torch.long)
        split_buf.speeds_norm = orig_speeds_norm[perm_t]
    elif speed_noise_mode != "none" and speed_noise_rel > 0.0:
        if normalizer is None:
            raise ValueError("normalizer must be provided when speed_noise_mode != 'none'.")
        noisy_spd = perturb_speeds_relative(
            split_buf.speeds_np,
            mode=speed_noise_mode,
            rel_level=speed_noise_rel,
            seed=speed_noise_seed,
        )
        noisy_norm = normalizer.normalize_speed(noisy_spd).astype(np.float32)
        split_buf.speeds_norm = torch.from_numpy(noisy_norm).to(device=orig_speeds_norm.device)

    pred_c = np.empty((total, F, Nt), dtype=np.complex64)
    true_c = np.empty((total, F, Nt), dtype=np.complex64)

    try:
        offset = 0
        for hist_b, target_phys_b, speed_b in split_buf.iter_batches(batch_size, shuffle=False):
            out_norm = model(hist_b, speed_b)
            out_phys = denorm(out_norm)

            out_np = out_phys.detach().cpu().numpy()
            tgt_np = target_phys_b.detach().cpu().numpy()
            bsz = out_np.shape[0]

            pred_c[offset : offset + bsz] = (
                out_np[:, :half].reshape(bsz, F, Nt) + 1j * out_np[:, half:].reshape(bsz, F, Nt)
            ).astype(np.complex64)
            true_c[offset : offset + bsz] = (
                tgt_np[:, :half].reshape(bsz, F, Nt) + 1j * tgt_np[:, half:].reshape(bsz, F, Nt)
            ).astype(np.complex64)
            offset += bsz
    finally:
        split_buf.speeds_norm = orig_speeds_norm

    speeds_rep = np.repeat(split_buf.speeds_np, split_buf.num_windows_per_traj)
    return pred_c, true_c, speeds_rep


def _evaluate_epoch_metrics(
    model: nn.Module,
    split_buf: VectorizedTrajectorySplit,
    denorm: DifferentiableDenormalizer,
    criterion: SampleNMSELoss,
    batch_size: int = 256,
) -> dict[str, float]:
    """Compute exact aggregate NMSE (linear & dB) and sample-mean NMSE loss."""
    model.eval()
    device = split_buf.device
    err_sum = torch.zeros((), dtype=torch.float64, device=device)
    sig_sum = torch.zeros((), dtype=torch.float64, device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    n_samples = 0

    with torch.no_grad():
        for hist_b, target_phys_b, speed_b in split_buf.iter_batches(batch_size, shuffle=False):
            out_phys = denorm(model(hist_b, speed_b))
            loss_b = criterion(out_phys, target_phys_b)
            bsz = int(hist_b.shape[0])
            loss_sum += loss_b.double() * bsz
            err_sum += torch.sum((out_phys - target_phys_b).double().square())
            sig_sum += torch.sum(target_phys_b.double().square())
            n_samples += bsz

    agg_nmse = float(err_sum.item()) / max(float(sig_sum.item()), 1e-15)
    agg_nmse_db = 10.0 * math.log10(max(agg_nmse, 1e-15))
    return {
        "sample_nmse_loss": float(loss_sum.item()) / max(n_samples, 1),
        "agg_nmse_linear": agg_nmse,
        "agg_nmse_db": agg_nmse_db,
    }


def train_model(
    model: nn.Module,
    train_buf: VectorizedTrajectorySplit,
    val_buf: VectorizedTrajectorySplit,
    normalizer: ChannelNormalizer,
    config: TrainConfig,
    run_dir: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train ``model`` with AdamW, early stopping, checkpointing, and logging."""
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)

    device = train_buf.device
    model = model.to(device)
    denorm = DifferentiableDenormalizer(normalizer, half_dim=train_buf.half_dim).to(device)
    criterion = SampleNMSELoss(eps=config.loss_eps)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=(device.type == "cuda"),
    )
    scheduler = None
    if config.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(config.max_epochs, 1),
            eta_min=config.min_lr,
        )
    elif config.lr_scheduler not in ("none", "", None):
        raise ValueError(f"Unsupported lr_scheduler='{config.lr_scheduler}'. Use 'cosine' or 'none'.")

    writer = None
    if config.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(run_dir / "tb"))
        except Exception:
            writer = None

    best_val_nmse = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    ckpt_path = run_dir / "best.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        criterion.reset_diagnostics()

        gen = torch.Generator(device="cpu").manual_seed(config.seed + epoch * 9973)
        train_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        train_n = 0

        for hist_b, target_phys_b, speed_b in train_buf.iter_batches(
            config.batch_size, shuffle=True, generator=gen
        ):
            optimizer.zero_grad(set_to_none=True)
            out_norm = model(hist_b, speed_b)
            out_phys = denorm(out_norm)
            loss = criterion(out_phys, target_phys_b)
            loss.backward()
            if config.grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm, foreach=True)
            optimizer.step()

            bsz = int(hist_b.shape[0])
            train_loss_sum += loss.detach().double() * bsz
            train_n += bsz

        train_loss = float(train_loss_sum.item()) / max(train_n, 1)
        low_pow_train = criterion.low_power_sample_count
        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        val_metrics = _evaluate_epoch_metrics(model, val_buf, denorm, criterion, batch_size=256)
        ep_sec = time.perf_counter() - ep_t0

        record = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_sample_nmse": round(train_loss, 6),
            "train_low_power_samples": low_pow_train,
            "val_sample_nmse": round(val_metrics["sample_nmse_loss"], 6),
            "val_agg_nmse_linear": round(val_metrics["agg_nmse_linear"], 6),
            "val_agg_nmse_db": round(val_metrics["agg_nmse_db"], 4),
            "epoch_seconds": round(ep_sec, 3),
        }
        history.append(record)

        if writer is not None:
            writer.add_scalar("loss/train_sample_nmse", train_loss, epoch)
            writer.add_scalar("loss/val_sample_nmse", val_metrics["sample_nmse_loss"], epoch)
            writer.add_scalar("metrics/val_agg_nmse_db", val_metrics["agg_nmse_db"], epoch)

        if val_metrics["agg_nmse_linear"] < best_val_nmse - 1e-6:
            best_val_nmse = val_metrics["agg_nmse_linear"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_nmse_linear": best_val_nmse,
                    "best_val_nmse_db": val_metrics["agg_nmse_db"],
                    "train_config": asdict(config),
                    "model_config": extra_metadata.get("model_config", {}) if extra_metadata else {},
                    "normalizer": normalizer.to_dict(),
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.early_stopping_patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    else:
        peak_vram_mib = 0.0

    total_sec = time.perf_counter() - t_start
    if writer is not None:
        writer.close()

    # Reload best weights into model before returning
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt_path),
        "model_name": config.model_name,
        "num_parameters": count_trainable_parameters(model),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": config.seed,
        "prediction_horizon": config.prediction_horizon,
        "learning_rate": config.learning_rate,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_nmse_linear": round(best_val_nmse, 6),
        "best_val_nmse_db": round(10.0 * math.log10(max(best_val_nmse, 1e-15)), 4),
        "total_train_seconds": round(total_sec, 3),
        "mean_epoch_seconds": round(total_sec / max(len(history), 1), 3),
        "peak_vram_mib": peak_vram_mib,
        "train_config": asdict(config),
        "extra_metadata": extra_metadata or {},
    }

    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(summary["train_config"], sort_keys=False), encoding="utf-8"
    )
    return summary
