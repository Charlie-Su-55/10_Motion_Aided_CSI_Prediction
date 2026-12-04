"""Week 5 stress-test training, evaluation, and publication figure generation.

Fixes the two main architectures strictly (no structural changes):
    - ``param_matched_csi_gru`` (residual=False, 62,421 params)
    - ``motion_gru_film``       (residual=False, 62,704 params)

Covers three core Week 5 experiments on ``data/cdl_full.npz`` (4,000 trajectories):
    1. Low history SNR stress test: ``L=8``, ``p in {1, 2, 4}`` ms,
       ``history_snr_db in {0, 5, 10, 15}`` dB (reusing Week 4 15 dB checkpoints).
    2. Short history window ablation: ``L=4`` vs ``L=8`` (and optional ``L=2``)
       at ``history_snr_db in {5, 15}`` dB, ``p in {2, 4}`` ms.
    3. Imperfect speed telemetry robustness: ``±10% / ±20% / ±30%`` relative
       uniform and Gaussian speed measurement error (clipped to >=0, averaged
       over 5 deterministic Monte Carlo seeds), compared against exact speed,
       ``param_matched_csi_gru``, and cross-trajectory ``motion-shuffle``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.dataset import CSISequenceDataset
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import load_split_manifest, verify_no_split_overlap
from motion_csi.evaluation.beamforming import calibrate_mrt_rho, design_mrt_precoder
from motion_csi.models.gru import count_trainable_parameters
from motion_csi.models.linear_ar import ComplexARPredictor
from motion_csi.models.motion_residual_gru import (
    MotionResidualGRU,
    build_param_matched_csi_gru,
)
from motion_csi.models.persistence import LastCSIPredictor
from motion_csi.training.losses import DifferentiableDenormalizer
from motion_csi.training.trainer import (
    TrainConfig,
    VectorizedTrajectorySplit,
    predict_split_complex,
    train_model,
)

MC_SEEDS = (901, 902, 903, 904, 905)


def run_dir_for(
    model_name: str,
    *,
    snr_db: float,
    history_length: int,
    horizon: int,
    seed: int = 42,
    runs_root: Path = Path("runs"),
) -> Path:
    """Canonical run directory path, reusing Week 4 checkpoints for (L=8, SNR=15 dB)."""
    snr_int = int(round(snr_db))
    if history_length == 8 and snr_int == 15:
        if model_name == "param_matched_csi_gru":
            return runs_root / f"w4_pm_csi_gru_p{horizon}_s{seed}"
        if model_name == "motion_gru_film":
            return runs_root / f"w4_motion_film_p{horizon}_s{seed}"
    short = "pm_csi_gru" if model_name == "param_matched_csi_gru" else "motion_film"
    return runs_root / f"w5_{short}_snr{snr_int}_L{history_length}_p{horizon}_s{seed}"


def build_fixed_model(model_name: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Construct the strictly frozen Week 5 architectures (residual=False)."""
    if model_name == "param_matched_csi_gru":
        cfg = {
            "model_name": "param_matched_csi_gru",
            "input_dim": 256,
            "proj_dim": 68,
            "hidden_size": 67,
            "num_layers": 1,
            "dropout": 0.0,
            "residual": False,
        }
        return build_param_matched_csi_gru(residual=False), cfg
    if model_name == "motion_gru_film":
        cfg = {
            "model_name": "motion_gru_film",
            "input_dim": 256,
            "proj_dim": 64,
            "hidden_size": 64,
            "num_layers": 1,
            "motion_embed_dim": 16,
            "fusion": "film",
            "dropout": 0.0,
            "residual": False,
        }
        return MotionResidualGRU(fusion="film", residual=False), cfg
    raise ValueError(f"Unexpected frozen Week 5 model: {model_name}")


def train_jobs(
    jobs: list[tuple[str, float, int, int]],
    *,
    dataset_path: Path,
    splits_dir: Path,
    seed: int = 42,
    batch_size: int = 256,
    max_epochs: int = 80,
    patience: int = 10,
    lr: float = 1e-3,
    min_lr: float = 1e-5,
) -> None:
    """Train all missing ``(model_name, snr_db, history_length, horizon)`` runs."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    arrays, _ = load_csi_npz(dataset_path)
    manifest = load_split_manifest(splits_dir / "splits.json")
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))
    normalizer = ChannelNormalizer.load_json(splits_dir / "normalizer.json")

    total_jobs = len(jobs)
    for idx, (model_name, snr_db, hist_len, horizon) in enumerate(jobs, start=1):
        rdir = run_dir_for(model_name, snr_db=snr_db, history_length=hist_len, horizon=horizon, seed=seed)
        if (rdir / "best.pt").is_file() and (rdir / "summary.json").is_file():
            print(f"[{idx}/{total_jobs}] SKIP (exists): {rdir}", flush=True)
            continue

        print(
            f"[{idx}/{total_jobs}] TRAIN {model_name} | SNR={snr_db:.0f} dB | L={hist_len} | p={horizon} ms -> {rdir}",
            flush=True,
        )
        train_buf = VectorizedTrajectorySplit(
            arrays,
            manifest.indices_for("train"),
            normalizer,
            history_length=hist_len,
            prediction_horizon=horizon,
            noisy_history=True,
            history_snr_db=snr_db,
            deterministic_noise=False,
            noise_seed=12345,
            device=device,
        )
        val_buf = VectorizedTrajectorySplit(
            arrays,
            manifest.indices_for("val"),
            normalizer,
            history_length=hist_len,
            prediction_horizon=horizon,
            noisy_history=True,
            history_snr_db=snr_db,
            deterministic_noise=True,
            noise_seed=12345,
            device=device,
        )
        model, model_cfg = build_fixed_model(model_name)
        train_cfg = TrainConfig(
            model_name=model_name,
            seed=seed,
            device=str(device),
            history_length=hist_len,
            prediction_horizon=horizon,
            noisy_history=True,
            history_snr_db=float(snr_db),
            fresh_train_noise=True,
            noise_seed=12345,
            batch_size=batch_size,
            max_epochs=max_epochs,
            early_stopping_patience=patience,
            learning_rate=lr,
            min_lr=min_lr,
            lr_scheduler="cosine",
            weight_decay=1e-4,
            grad_clip_norm=1.0,
            loss_eps=1e-8,
            use_tensorboard=False,
        )
        summary = train_model(
            model=model,
            train_buf=train_buf,
            val_buf=val_buf,
            normalizer=normalizer,
            config=train_cfg,
            run_dir=rdir,
            extra_metadata={
                "dataset_path": str(dataset_path),
                "splits_dir": str(splits_dir),
                "model_config": model_cfg,
            },
        )
        print(
            f"    -> DONE in {summary['total_train_seconds']:.1f}s "
            f"({summary['mean_epoch_seconds']:.2f}s/ep) | "
            f"best_ep={summary['best_epoch']} | val_nmse={summary['best_val_nmse_db']:.3f} dB",
            flush=True,
        )


def _eval_pred_rows(
    h_pred: np.ndarray,
    h_true: np.ndarray,
    speeds: np.ndarray,
    *,
    experiment: str,
    method: str,
    num_parameters: int,
    history_snr_db: float,
    history_length: int,
    horizon: int,
    train_mean_power: float,
    mrt_snr_ref_db: float = 10.0,
    speed_noise_mode: str = "none",
    speed_noise_rel: float = 0.0,
    gain_oracle_cache: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    eps = 1e-12
    pred_c = np.asarray(h_pred, dtype=np.complex128)
    true_c = np.asarray(h_true, dtype=np.complex128)

    w_pred = design_mrt_precoder(pred_c, eps=eps)
    gain_pred = np.abs(np.sum(true_c * w_pred, axis=-1)) ** 2
    if gain_oracle_cache is not None:
        gain_oracle = gain_oracle_cache
    else:
        w_oracle = design_mrt_precoder(true_c, eps=eps)
        gain_oracle = np.abs(np.sum(true_c * w_oracle, axis=-1)) ** 2

    norm_bf_all = np.where(gain_oracle > eps, gain_pred / np.maximum(gain_oracle, eps), 1.0)
    err_sq = np.sum(np.abs(pred_c - true_c) ** 2, axis=(1, 2))
    sig_sq = np.sum(np.abs(true_c) ** 2, axis=(1, 2))
    rho = calibrate_mrt_rho(snr_ref_db=mrt_snr_ref_db, train_mean_power=train_mean_power)

    rounded_spd = np.round(speeds.astype(np.float64), 4)
    groups: list[tuple[str, np.ndarray]] = [("all", np.ones(len(speeds), dtype=bool))]
    for v in sorted(float(x) for x in np.unique(rounded_spd)):
        groups.append((f"{v:.1f}", np.isclose(rounded_spd, v, atol=1e-4)))

    rows: list[dict[str, Any]] = []
    for spd_label, mask in groups:
        if method == "oracle_csi":
            nmse_lin = 0.0
            nmse_db = float("nan")
        else:
            nmse_lin = float(np.sum(err_sq[mask])) / max(float(np.sum(sig_sq[mask])), 1e-15)
            nmse_db = 10.0 * float(np.log10(max(nmse_lin, 1e-15)))

        rate_pred = np.log2(1.0 + rho * gain_pred[mask])
        rate_oracle = np.log2(1.0 + rho * gain_oracle[mask])
        max_viol = float(np.max(rate_pred - rate_oracle))
        if max_viol > 1e-6:
            raise RuntimeError(
                f"Oracle MRT bound violated by {max_viol:.3e} for {experiment}/{method}"
            )
        r_pred = float(np.mean(rate_pred))
        r_orac = float(np.mean(rate_oracle))
        rows.append(
            {
                "experiment": experiment,
                "history_snr_db": float(history_snr_db),
                "history_length": int(history_length),
                "horizon_ms": int(horizon),
                "speed_mps": spd_label,
                "method": method,
                "speed_noise_mode": speed_noise_mode,
                "speed_noise_rel": float(speed_noise_rel),
                "num_parameters": int(num_parameters),
                "num_windows": int(np.sum(mask)),
                "nmse_linear": round(nmse_lin, 6),
                "nmse_db": np.nan if not np.isfinite(nmse_db) else round(nmse_db, 4),
                "mrt_snr_ref_db": float(mrt_snr_ref_db),
                "mrt_rho": round(rho, 6),
                "mrt_rate_bps_hz": round(r_pred, 6),
                "oracle_rate_bps_hz": round(r_orac, 6),
                "rate_gap_bps_hz": round(r_orac - r_pred, 6),
                "normalized_bf_gain": round(float(np.mean(norm_bf_all[mask])), 6),
            }
        )
    return rows


def _load_model_checkpoint(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    m_name = ckpt["model_config"]["model_name"]
    model, _ = build_fixed_model(m_name)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, count_trainable_parameters(model)


def run_all_evaluations(
    *,
    dataset_path: Path,
    splits_dir: Path,
    out_csv: Path,
    figures_dir: Path,
    seed: int = 42,
    include_l2: bool = False,
) -> pd.DataFrame:
    """Evaluate Experiments 1, 2, and 3 on the 600-trajectory test split and plot figures."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    arrays, _ = load_csi_npz(dataset_path)
    manifest = load_split_manifest(splits_dir / "splits.json")
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))
    normalizer = ChannelNormalizer.load_json(splits_dir / "normalizer.json")
    denorm = DifferentiableDenormalizer(normalizer, half_dim=16 * 8).to(device)
    last_csi = LastCSIPredictor()

    all_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Experiment 1: Low History SNR Stress Test (L=8, SNR in {0,5,10,15}, p in {1,2,4})
    # ------------------------------------------------------------------
    print("Evaluating Experiment 1: Low History SNR Stress Test (0/5/10/15 dB, L=8, p=1/2/4)...", flush=True)
    for snr_db in (0.0, 5.0, 10.0, 15.0):
        for p in (1, 2, 4):
            tr_ds = CSISequenceDataset.from_manifest(
                arrays, manifest, "train", normalizer,
                history_length=8, prediction_horizon=p,
                noisy_history=True, history_snr_db=snr_db,
                deterministic_noise=True, noise_seed=12345,
            )
            te_ds = CSISequenceDataset.from_manifest(
                arrays, manifest, "test", normalizer,
                history_length=8, prediction_horizon=p,
                noisy_history=True, history_snr_db=snr_db,
                deterministic_noise=True, noise_seed=12345,
            )
            h_obs_tr = tr_ds.h_obs_fixed if tr_ds.h_obs_fixed is not None else tr_ds.h_clean
            h_hist_te, h_true_te, spd_te, _ = te_ds.get_complex_windows()

            w_orac = design_mrt_precoder(h_true_te)
            gain_orac = np.abs(np.sum(h_true_te.astype(np.complex128) * w_orac, axis=-1)) ** 2

            ar8 = ComplexARPredictor(order=8, ridge_lambda=1e-4, speed_conditioned=False).fit_from_trajectories(
                h_obs_tr, tr_ds.h_clean, history_length=8, horizon=p
            )
            ar8_spd = ComplexARPredictor(order=8, ridge_lambda=1e-4, speed_conditioned=True).fit_from_trajectories(
                h_obs_tr, tr_ds.h_clean, history_length=8, horizon=p, speeds_traj=tr_ds.speed
            )

            classical = [
                ("oracle_csi", 0, h_true_te),
                ("last_csi", 0, last_csi.predict(h_hist_te, horizon=p)),
                ("ar8", 8, ar8.predict(h_hist_te, horizon=p)),
                ("ar8_speed", 32, ar8_spd.predict(h_hist_te, speeds=spd_te, horizon=p)),
            ]
            for m_name, n_par, h_pred in classical:
                all_rows.extend(
                    _eval_pred_rows(
                        h_pred, h_true_te, spd_te,
                        experiment="snr_stress", method=m_name, num_parameters=n_par,
                        history_snr_db=snr_db, history_length=8, horizon=p,
                        train_mean_power=normalizer.train_mean_power,
                        gain_oracle_cache=gain_orac,
                    )
                )

            test_buf = VectorizedTrajectorySplit(
                arrays, manifest.indices_for("test"), normalizer,
                history_length=8, prediction_horizon=p,
                noisy_history=True, history_snr_db=snr_db,
                deterministic_noise=True, noise_seed=12345, device=device,
            )
            for m_name in ("param_matched_csi_gru", "motion_gru_film"):
                rdir = run_dir_for(m_name, snr_db=snr_db, history_length=8, horizon=p, seed=seed)
                model, n_par = _load_model_checkpoint(rdir, device)
                h_pred, h_true_m, spd_m = predict_split_complex(model, test_buf, denorm, batch_size=256)
                all_rows.extend(
                    _eval_pred_rows(
                        h_pred, h_true_m, spd_m,
                        experiment="snr_stress", method=m_name, num_parameters=n_par,
                        history_snr_db=snr_db, history_length=8, horizon=p,
                        train_mean_power=normalizer.train_mean_power,
                        gain_oracle_cache=gain_orac,
                    )
                )

                # Experiment 3: Imperfect Speed Telemetry Robustness on motion_gru_film
                if m_name == "motion_gru_film" and snr_db in (5.0, 15.0):
                    # Exact speed (0%)
                    all_rows.extend(
                        _eval_pred_rows(
                            h_pred, h_true_m, spd_m,
                            experiment="speed_noise", method="motion_gru_film", num_parameters=n_par,
                            history_snr_db=snr_db, history_length=8, horizon=p,
                            train_mean_power=normalizer.train_mean_power,
                            speed_noise_mode="exact", speed_noise_rel=0.0,
                            gain_oracle_cache=gain_orac,
                        )
                    )
                    # Uniform & Gaussian relative errors (+/-10%, +/-20%, +/-30%) averaged over 5 MC seeds
                    for mode in ("uniform", "gaussian"):
                        for rel in (0.10, 0.20, 0.30):
                            mc_rows: list[dict[str, Any]] = []
                            for mc_seed in MC_SEEDS:
                                hp_n, ht_n, sp_n = predict_split_complex(
                                    model, test_buf, denorm, batch_size=256,
                                    speed_noise_mode=mode, speed_noise_rel=rel,
                                    speed_noise_seed=mc_seed, normalizer=normalizer,
                                )
                                mc_rows.extend(
                                    _eval_pred_rows(
                                        hp_n, ht_n, sp_n,
                                        experiment="speed_noise", method="motion_gru_film", num_parameters=n_par,
                                        history_snr_db=snr_db, history_length=8, horizon=p,
                                        train_mean_power=normalizer.train_mean_power,
                                        speed_noise_mode=mode, speed_noise_rel=rel,
                                        gain_oracle_cache=gain_orac,
                                    )
                                )
                            # Aggregate 5 MC seeds by speed_mps cleanly (recompute dB from mean linear NMSE)
                            mc_df = pd.DataFrame(mc_rows)
                            for spd_label, grp in mc_df.groupby("speed_mps", sort=False):
                                mean_lin = float(grp["nmse_linear"].mean())
                                mean_db = 10.0 * float(np.log10(max(mean_lin, 1e-15)))
                                mean_rate = float(grp["mrt_rate_bps_hz"].mean())
                                orac_rate = float(grp["oracle_rate_bps_hz"].iloc[0])
                                row0 = grp.iloc[0].to_dict()
                                row0["nmse_linear"] = round(mean_lin, 6)
                                row0["nmse_db"] = round(mean_db, 4)
                                row0["mrt_rate_bps_hz"] = round(mean_rate, 6)
                                row0["rate_gap_bps_hz"] = round(orac_rate - mean_rate, 6)
                                row0["normalized_bf_gain"] = round(float(grp["normalized_bf_gain"].mean()), 6)
                                all_rows.append(row0)

                    # Cross-trajectory motion-shuffle reference
                    hp_s, ht_s, sp_s = predict_split_complex(
                        model, test_buf, denorm, batch_size=256, shuffle_speed_seed=999
                    )
                    all_rows.extend(
                        _eval_pred_rows(
                            hp_s, ht_s, sp_s,
                            experiment="speed_noise", method="motion_gru_film_shuffled", num_parameters=n_par,
                            history_snr_db=snr_db, history_length=8, horizon=p,
                            train_mean_power=normalizer.train_mean_power,
                            speed_noise_mode="shuffled", speed_noise_rel=1.0,
                            gain_oracle_cache=gain_orac,
                        )
                    )

    # ------------------------------------------------------------------
    # Experiment 2: Short History Window Ablation (L=4 vs L=8 [optional L=2], SNR in {5,15}, p in {2,4})
    # ------------------------------------------------------------------
    win_lengths = (2, 4, 8) if include_l2 else (4, 8)
    print(f"Evaluating Experiment 2: Short History Window Ablation (L={win_lengths}, SNR=5/15 dB, p=2/4)...", flush=True)
    for hist_len in win_lengths:
        for snr_db in (5.0, 15.0):
            if hist_len == 2 and snr_db != 5.0:
                continue
            for p in (2, 4):
                tr_ds = CSISequenceDataset.from_manifest(
                    arrays, manifest, "train", normalizer,
                    history_length=hist_len, prediction_horizon=p,
                    noisy_history=True, history_snr_db=snr_db,
                    deterministic_noise=True, noise_seed=12345,
                )
                te_ds = CSISequenceDataset.from_manifest(
                    arrays, manifest, "test", normalizer,
                    history_length=hist_len, prediction_horizon=p,
                    noisy_history=True, history_snr_db=snr_db,
                    deterministic_noise=True, noise_seed=12345,
                )
                h_obs_tr = tr_ds.h_obs_fixed if tr_ds.h_obs_fixed is not None else tr_ds.h_clean
                h_hist_te, h_true_te, spd_te, _ = te_ds.get_complex_windows()
                w_orac = design_mrt_precoder(h_true_te)
                gain_orac = np.abs(np.sum(h_true_te.astype(np.complex128) * w_orac, axis=-1)) ** 2

                ar_l = ComplexARPredictor(
                    order=hist_len, ridge_lambda=1e-4, speed_conditioned=False
                ).fit_from_trajectories(h_obs_tr, tr_ds.h_clean, history_length=hist_len, horizon=p)

                for m_name, n_par, h_pred in (
                    ("oracle_csi", 0, h_true_te),
                    ("last_csi", 0, last_csi.predict(h_hist_te, horizon=p)),
                    (f"ar{hist_len}", hist_len, ar_l.predict(h_hist_te, horizon=p)),
                ):
                    all_rows.extend(
                        _eval_pred_rows(
                            h_pred, h_true_te, spd_te,
                            experiment="short_window", method=m_name, num_parameters=n_par,
                            history_snr_db=snr_db, history_length=hist_len, horizon=p,
                            train_mean_power=normalizer.train_mean_power,
                            gain_oracle_cache=gain_orac,
                        )
                    )

                test_buf = VectorizedTrajectorySplit(
                    arrays, manifest.indices_for("test"), normalizer,
                    history_length=hist_len, prediction_horizon=p,
                    noisy_history=True, history_snr_db=snr_db,
                    deterministic_noise=True, noise_seed=12345, device=device,
                )
                for m_name in ("param_matched_csi_gru", "motion_gru_film"):
                    rdir = run_dir_for(m_name, snr_db=snr_db, history_length=hist_len, horizon=p, seed=seed)
                    model, n_par = _load_model_checkpoint(rdir, device)
                    h_pred, h_true_m, spd_m = predict_split_complex(model, test_buf, denorm, batch_size=256)
                    all_rows.extend(
                        _eval_pred_rows(
                            h_pred, h_true_m, spd_m,
                            experiment="short_window", method=m_name, num_parameters=n_par,
                            history_snr_db=snr_db, history_length=hist_len, horizon=p,
                            train_mean_power=normalizer.train_mean_power,
                            gain_oracle_cache=gain_orac,
                        )
                    )

    df = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved unified Week 5 metrics CSV: {out_csv} ({len(df)} rows)", flush=True)

    plot_week5_figures(df, figures_dir)
    return df


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.4,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 260,
            "figure.dpi": 150,
        }
    )


def plot_week5_figures(df: pd.DataFrame, figures_dir: Path) -> None:
    """Render the 3 publication-grade Week 5 figures with zero overlap."""
    _configure_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    styles = {
        "oracle_csi": ("Oracle CSI (B5)", "#111111", "--", "*"),
        "last_csi": ("Last CSI (B0)", "#D55E00", "-", "o"),
        "ar8": ("AR(8) Global (L=8)", "#56B4E9", "-", "D"),
        "ar8_speed": ("AR(8) Speed-Cond.", "#009E73", "-.", "^"),
        "param_matched_csi_gru": ("Param-Matched CSI-GRU (62.4k)", "#E69F00", "--", "s"),
        "motion_gru_film": ("Motion-GRU FiLM (62.7k)", "#0072B2", "-", "h"),
    }

    # ------------------------------------------------------------------
    # Figure 1: nmse_vs_hist_snr.png (p=2 ms & p=4 ms, L=8, overall test NMSE)
    # ------------------------------------------------------------------
    snr_df = df[(df["experiment"] == "snr_stress") & (df["speed_mps"] == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    for ax, p in zip(axes, (2, 4)):
        sub = snr_df[snr_df["horizon_ms"] == p]
        for key in ("last_csi", "ar8", "ar8_speed", "param_matched_csi_gru", "motion_gru_film"):
            label, color, ls, marker = styles[key]
            m_df = sub[sub["method"] == key].sort_values("history_snr_db")
            ax.plot(
                m_df["history_snr_db"],
                m_df["nmse_db"],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.2,
                linewidth=2.1,
                label=label,
            )
        # Annotate FiLM gain over Param-Matched CSI-GRU at 0 dB and 15 dB cleanly below/above curve
        pm = sub[sub["method"] == "param_matched_csi_gru"].set_index("history_snr_db")["nmse_db"]
        fm = sub[sub["method"] == "motion_gru_film"].set_index("history_snr_db")["nmse_db"]
        for snr_pt, dx, dy in ((0.0, 0.5, -2.5), (5.0, 0.3, -2.6)):
            if snr_pt in pm.index and snr_pt in fm.index:
                gain = float(pm.loc[snr_pt] - fm.loc[snr_pt])
                ax.annotate(
                    f"+{gain:.2f} dB",
                    xy=(snr_pt, float(fm.loc[snr_pt])),
                    xytext=(snr_pt + dx, float(fm.loc[snr_pt]) + dy),
                    fontsize=8.3,
                    fontweight="bold",
                    color="#00528A",
                    arrowprops={"arrowstyle": "->", "color": "#00528A", "lw": 0.9},
                )
        ax.set_title(f"({'a' if p == 2 else 'b'}) Prediction Horizon $p = {p}$ ms ($L = 8$)")
        ax.set_xlabel("History CSI Observation SNR (dB)")
        ax.set_xticks([0, 5, 10, 15])
    axes[0].set_ylabel("Test NMSE (dB) [lower is better]")
    # Give extra bottom margin for annotations
    ymin, ymax = axes[0].get_ylim()
    axes[0].set_ylim(ymin - 2.2, ymax + 0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05),
        ncol=5, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    fig.savefig(figures_dir / "nmse_vs_hist_snr.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: rate_vs_horizon_low_snr.png (SNR=0 dB & SNR=5 dB, MRT SNR_0=10 dB)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    for ax, (snr_pt, panel_lbl) in zip(axes, ((0.0, "(a) Low History SNR = 0 dB ($L = 8$)"), (5.0, "(b) Low History SNR = 5 dB ($L = 8$)"))):
        sub = snr_df[snr_df["history_snr_db"] == snr_pt]
        for key in ("oracle_csi", "last_csi", "ar8", "param_matched_csi_gru", "motion_gru_film"):
            label, color, ls, marker = styles[key]
            m_df = sub[sub["method"] == key].sort_values("horizon_ms")
            ax.plot(
                m_df["horizon_ms"],
                m_df["mrt_rate_bps_hz"],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.2,
                linewidth=2.1,
                label=label,
            )
        ax.set_title(panel_lbl)
        ax.set_xlabel("Prediction horizon $p$ (ms)")
        ax.set_xticks([1, 2, 4])
    axes[0].set_ylabel("Single-User MRT Rate (bps/Hz, $\\mathrm{SNR}_0=10$ dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05),
        ncol=5, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    fig.savefig(figures_dir / "rate_vs_horizon_low_snr.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: speed_noise_robustness.png (SNR=5 dB & SNR=15 dB, p=2 & p=4 ms)
    # ------------------------------------------------------------------
    rob_df = df[(df["experiment"] == "speed_noise") & (df["speed_mps"] == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
    x_pos = np.array([0, 1, 2, 3, 4], dtype=np.float64)
    x_labels = ["Exact\n(0%)", "±10%", "±20%", "±30%", "Shuffled"]

    for ax, (snr_pt, title) in zip(
        axes,
        (
            (5.0, "(a) History SNR = 5 dB ($p = 4$ ms, $L = 8$)"),
            (15.0, "(b) History SNR = 15 dB ($p = 4$ ms, $L = 8$)"),
        ),
    ):
        sub_r = rob_df[(rob_df["history_snr_db"] == snr_pt) & (rob_df["horizon_ms"] == 4)]
        exact_val = float(sub_r[sub_r["speed_noise_mode"] == "exact"]["nmse_db"].iloc[0])
        shuf_val = float(sub_r[sub_r["speed_noise_mode"] == "shuffled"]["nmse_db"].iloc[0])

        u_vals = [exact_val] + [
            float(sub_r[(sub_r["speed_noise_mode"] == "uniform") & (np.isclose(sub_r["speed_noise_rel"], r))]["nmse_db"].iloc[0])
            for r in (0.10, 0.20, 0.30)
        ] + [shuf_val]
        g_vals = [exact_val] + [
            float(sub_r[(sub_r["speed_noise_mode"] == "gaussian") & (np.isclose(sub_r["speed_noise_rel"], r))]["nmse_db"].iloc[0])
            for r in (0.10, 0.20, 0.30)
        ] + [shuf_val]

        # Param-matched CSI-GRU reference line at identical (snr_pt, p=4, L=8)
        pm_ref = float(
            snr_df[
                (snr_df["history_snr_db"] == snr_pt)
                & (snr_df["horizon_ms"] == 4)
                & (snr_df["method"] == "param_matched_csi_gru")
            ]["nmse_db"].iloc[0]
        )

        ax.plot(x_pos, u_vals, color="#0072B2", marker="o", markersize=6.2, linewidth=2.1, label="Motion-GRU FiLM (Uniform rel. err.)")
        ax.plot(x_pos, g_vals, color="#009E73", marker="s", markersize=5.8, linewidth=2.0, linestyle="-.", label="Motion-GRU FiLM (Gaussian rel. err.)")
        ax.axhline(pm_ref, color="#E69F00", linestyle="--", linewidth=1.9, label="Param-Matched CSI-GRU (No Speed)")

        # Annotate exact, +/-20%, and shuffled values cleanly away from the dashed reference line
        ax.annotate(f"{exact_val:.2f}", (0, exact_val), textcoords="offset points", xytext=(6, -13), fontsize=8.0, color="#00528A")
        ax.annotate(f"{u_vals[2]:.2f}", (2, u_vals[2]), textcoords="offset points", xytext=(-10, 8), fontsize=8.0, color="#00528A")
        ax.annotate(f"{shuf_val:.2f}", (4, shuf_val), textcoords="offset points", xytext=(-30, 7), fontsize=8.0, color="#00528A")

        ax.set_title(title)
        ax.set_xlabel("Speed Telemetry Perturbation")
        ax.set_ylabel("Test NMSE (dB) [lower is better]")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo - 1.4, yhi + 1.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05),
        ncol=3, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    fig.savefig(figures_dir / "speed_noise_robustness.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Week 5 stress-test training, evaluation, and plotting.")
    parser.add_argument(
        "--stage",
        choices=("train_snr", "train_short_win", "eval", "all"),
        required=True,
    )
    parser.add_argument("--data", type=Path, default=Path("data/cdl_full.npz"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/cdl_full_splits_seed42"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/week5_stress_metrics.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-l2", action="store_true", help="Also run optional L=2 at SNR=5 dB, p=2/4.")
    args = parser.parse_args()

    if args.stage in ("train_snr", "all"):
        snr_jobs = [
            (m, snr, 8, p)
            for snr in (0.0, 5.0, 10.0, 15.0)
            for p in (1, 2, 4)
            for m in ("param_matched_csi_gru", "motion_gru_film")
        ]
        train_jobs(snr_jobs, dataset_path=args.data, splits_dir=args.splits_dir, seed=args.seed)

    if args.stage in ("train_short_win", "all"):
        win_jobs = [
            (m, snr, 4, p)
            for snr in (5.0, 15.0)
            for p in (2, 4)
            for m in ("param_matched_csi_gru", "motion_gru_film")
        ]
        if args.include_l2:
            win_jobs.extend(
                (m, 5.0, 2, p)
                for p in (2, 4)
                for m in ("param_matched_csi_gru", "motion_gru_film")
            )
        train_jobs(win_jobs, dataset_path=args.data, splits_dir=args.splits_dir, seed=args.seed)

    if args.stage in ("eval", "all"):
        run_all_evaluations(
            dataset_path=args.data,
            splits_dir=args.splits_dir,
            out_csv=args.out_csv,
            figures_dir=args.figures_dir,
            seed=args.seed,
            include_l2=args.include_l2,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
