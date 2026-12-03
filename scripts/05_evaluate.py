"""Evaluate non-learning baselines (Last CSI, AR(2), AR(8)) and trained neural models.

Examples
--------
Evaluate all non-learning baselines on the full 4000-trajectory dataset::

    python scripts/05_evaluate.py --mode baselines --data data/cdl_full.npz --splits-dir data/cdl_full_splits_seed42 --out-csv results/full_baselines.csv

Evaluate one or more trained run directories alongside baselines::

    python scripts/05_evaluate.py --mode run --run-dirs runs/csi_gru_p1_lr1e-3_seed42 runs/csi_gru_p2_lr1e-3_seed42 runs/csi_gru_p4_lr1e-3_seed42 --out-csv results/week3_csi_gru_eval.csv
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
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.dataset import CSISequenceDataset
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import load_split_manifest, verify_no_split_overlap
from motion_csi.evaluation.beamforming import (
    calibrate_mrt_rho,
    design_mrt_precoder,
)
from motion_csi.evaluation.nmse import compute_nmse
from motion_csi.models.gru import CSIOnlyGRU, count_trainable_parameters
from motion_csi.models.linear_ar import ComplexARPredictor, LinearExtrapolationPredictor
from motion_csi.models.motion_residual_gru import (
    MotionResidualGRU,
    build_param_matched_csi_gru,
)
from motion_csi.models.persistence import LastCSIPredictor
from motion_csi.training.losses import DifferentiableDenormalizer
from motion_csi.training.trainer import VectorizedTrajectorySplit, predict_split_complex


def _evaluate_predictions(
    h_pred: np.ndarray,
    h_true: np.ndarray,
    speeds: np.ndarray,
    *,
    method_name: str,
    history_mode: str,
    history_snr_db: float | None,
    horizon: int,
    snr_db_grid: list[float],
    train_mean_power: float,
    split_name: str,
    gain_oracle_cache: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute overall and per-speed NMSE + MRT rate rows for one predictor."""
    eps = 1e-12
    pred_c = np.asarray(h_pred, dtype=np.complex128)
    true_c = np.asarray(h_true, dtype=np.complex128)

    # Compute MRT beamforming gains ONCE across all N samples and F subcarriers
    w_pred = design_mrt_precoder(pred_c, eps=eps)
    gain_pred = np.abs(np.sum(true_c * w_pred, axis=-1)) ** 2  # [N, F]
    if gain_oracle_cache is not None:
        gain_oracle = gain_oracle_cache
    else:
        w_oracle = design_mrt_precoder(true_c, eps=eps)
        gain_oracle = np.abs(np.sum(true_c * w_oracle, axis=-1)) ** 2  # [N, F]

    norm_bf_all = np.where(gain_oracle > eps, gain_pred / np.maximum(gain_oracle, eps), 1.0)
    err_sq_per_sample = np.sum(np.abs(pred_c - true_c) ** 2, axis=(1, 2))
    sig_sq_per_sample = np.sum(np.abs(true_c) ** 2, axis=(1, 2))

    rows: list[dict[str, Any]] = []
    rounded_speeds = np.round(speeds.astype(np.float64), 4)
    speed_groups: list[tuple[str, np.ndarray]] = [("all", np.ones(len(speeds), dtype=bool))]
    for v in sorted(float(x) for x in np.unique(rounded_speeds)):
        speed_groups.append((f"{v:.1f}", np.isclose(rounded_speeds, v, atol=1e-4)))

    for speed_label, mask in speed_groups:
        if method_name == "oracle_csi":
            nmse_lin = 0.0
            nmse_db = float("-inf")
        else:
            err_sum = float(np.sum(err_sq_per_sample[mask]))
            sig_sum = float(np.sum(sig_sq_per_sample[mask]))
            nmse_lin = err_sum / max(sig_sum, 1e-15)
            nmse_db = 10.0 * float(np.log10(max(nmse_lin, 1e-15)))

        gp_s = gain_pred[mask]
        go_s = gain_oracle[mask]
        bf_s = float(np.mean(norm_bf_all[mask]))
        n_win = int(np.sum(mask))

        for snr_db in snr_db_grid:
            rho = calibrate_mrt_rho(snr_ref_db=snr_db, train_mean_power=train_mean_power)
            rate_pred_nf = np.log2(1.0 + rho * gp_s)
            rate_oracle_nf = np.log2(1.0 + rho * go_s)
            max_viol = float(np.max(rate_pred_nf - rate_oracle_nf))
            if max_viol > 1e-6:
                raise RuntimeError(
                    f"Oracle MRT bound violated by {max_viol:.3e} "
                    f"for method={method_name}, speed={speed_label}, p={horizon}, snr={snr_db}"
                )
            mean_rate = float(np.mean(rate_pred_nf))
            mean_oracle = float(np.mean(rate_oracle_nf))
            rows.append(
                {
                    "split": split_name,
                    "history_mode": history_mode,
                    "history_snr_db": np.nan if history_snr_db is None else float(history_snr_db),
                    "method": method_name,
                    "horizon_ms": int(horizon),
                    "speed_mps": speed_label,
                    "num_windows": n_win,
                    "nmse_linear": round(nmse_lin, 6),
                    "nmse_db": np.nan if not np.isfinite(nmse_db) else round(nmse_db, 4),
                    "mrt_snr_ref_db": float(snr_db),
                    "mrt_rho": round(rho, 6),
                    "mrt_rate_bps_hz": round(mean_rate, 6),
                    "oracle_rate_bps_hz": round(mean_oracle, 6),
                    "rate_gap_bps_hz": round(mean_oracle - mean_rate, 6),
                    "normalized_bf_gain": round(bf_s, 6),
                }
            )
    return rows


def run_nonlearning_baselines(
    dataset_path: Path,
    splits_dir: Path,
    *,
    horizons: list[int],
    snr_db_grid: list[float],
    history_length: int = 8,
    noisy_history_snr_db: float = 15.0,
    eval_split: str = "test",
    ridge_lambda: float = 1e-4,
    noise_seed: int = 12345,
) -> pd.DataFrame:
    """Evaluate B0 (Last CSI), Linear Extrap, AR(2), AR(8), speed-cond AR, and Oracle CSI."""
    arrays, _ = load_csi_npz(dataset_path)
    manifest = load_split_manifest(splits_dir / "splits.json")
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))
    normalizer = ChannelNormalizer.load_json(splits_dir / "normalizer.json")

    all_rows: list[dict[str, Any]] = []
    history_configs: list[tuple[str, bool, float | None]] = [
        ("oracle_history", False, None),
        ("noisy_history", True, noisy_history_snr_db),
    ]

    last_csi = LastCSIPredictor()
    lin_extrap = LinearExtrapolationPredictor()

    for history_mode, noisy_flag, hist_snr in history_configs:
        for p in horizons:
            train_ds = CSISequenceDataset.from_manifest(
                arrays,
                manifest,
                "train",
                normalizer,
                history_length=history_length,
                prediction_horizon=p,
                noisy_history=noisy_flag,
                history_snr_db=hist_snr,
                deterministic_noise=True,
                noise_seed=noise_seed,
            )
            eval_ds = CSISequenceDataset.from_manifest(
                arrays,
                manifest,
                eval_split,
                normalizer,
                history_length=history_length,
                prediction_horizon=p,
                noisy_history=noisy_flag,
                history_snr_db=hist_snr,
                deterministic_noise=True,
                noise_seed=noise_seed,
            )

            h_obs_tr = train_ds.h_obs_fixed if train_ds.h_obs_fixed is not None else train_ds.h_clean
            h_hist_ev, h_tgt_ev, spd_ev, _ = eval_ds.get_complex_windows()

            ar2 = ComplexARPredictor(order=2, ridge_lambda=ridge_lambda, speed_conditioned=False).fit_from_trajectories(
                h_obs_tr, train_ds.h_clean, history_length=history_length, horizon=p
            )
            ar2_spd = ComplexARPredictor(order=2, ridge_lambda=ridge_lambda, speed_conditioned=True).fit_from_trajectories(
                h_obs_tr,
                train_ds.h_clean,
                history_length=history_length,
                horizon=p,
                speeds_traj=train_ds.speed,
            )
            ar8 = ComplexARPredictor(
                order=history_length, ridge_lambda=ridge_lambda, speed_conditioned=False
            ).fit_from_trajectories(
                h_obs_tr, train_ds.h_clean, history_length=history_length, horizon=p
            )
            ar8_spd = ComplexARPredictor(
                order=history_length, ridge_lambda=ridge_lambda, speed_conditioned=True
            ).fit_from_trajectories(
                h_obs_tr,
                train_ds.h_clean,
                history_length=history_length,
                horizon=p,
                speeds_traj=train_ds.speed,
            )

            predictions = {
                "oracle_csi": h_tgt_ev,
                "last_csi": last_csi.predict(h_hist_ev, horizon=p),
                "linear_extrap": lin_extrap.predict(h_hist_ev, horizon=p),
                "ar2": ar2.predict(h_hist_ev, horizon=p),
                "ar2_speed": ar2_spd.predict(h_hist_ev, speeds=spd_ev, horizon=p),
                f"ar{history_length}": ar8.predict(h_hist_ev, horizon=p),
                f"ar{history_length}_speed": ar8_spd.predict(h_hist_ev, speeds=spd_ev, horizon=p),
            }

            for method_name, h_pred in predictions.items():
                all_rows.extend(
                    _evaluate_predictions(
                        h_pred,
                        h_tgt_ev,
                        spd_ev,
                        method_name=method_name,
                        history_mode=history_mode,
                        history_snr_db=hist_snr,
                        horizon=p,
                        snr_db_grid=snr_db_grid,
                        train_mean_power=normalizer.train_mean_power,
                        split_name=eval_split,
                    )
                )

    return pd.DataFrame(all_rows)


def evaluate_trained_run(
    run_dir: Path,
    *,
    dataset_path: Path,
    splits_dir: Path,
    snr_db_grid: list[float],
    eval_split: str = "test",
    device_str: str = "auto",
    method_label: str | None = None,
    eval_motion_shuffle: bool = False,
    shuffle_seed: int = 999,
) -> list[dict[str, Any]]:
    """Load ``best.pt`` from ``run_dir`` and evaluate on deterministic test/val split."""
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    tr_cfg = ckpt["train_config"]
    model_cfg = ckpt["model_config"]
    normalizer = ChannelNormalizer.from_dict(ckpt["normalizer"])

    device = torch.device(
        "cuda:0" if (device_str == "auto" and torch.cuda.is_available()) else (
            "cuda:0" if device_str == "cuda" else ("cpu" if device_str == "auto" else device_str)
        )
    )

    m_name = model_cfg.get("model_name", tr_cfg.get("model_name", "csi_gru"))
    is_motion_model = False
    if m_name in ("csi_gru", "gru_csi_only"):
        model = CSIOnlyGRU(
            input_dim=int(model_cfg["input_dim"]),
            proj_dim=int(model_cfg["proj_dim"]),
            hidden_size=int(model_cfg["hidden_size"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
            residual=bool(model_cfg.get("residual", True)),
        )
    elif m_name == "param_matched_csi_gru":
        model = build_param_matched_csi_gru(
            input_dim=int(model_cfg["input_dim"]),
            proj_dim=int(model_cfg["proj_dim"]),
            hidden_size=int(model_cfg["hidden_size"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
            residual=bool(model_cfg.get("residual", False)),
        )
    elif m_name in ("motion_gru_concat", "motion_gru_film", "motion_gru"):
        is_motion_model = True
        fusion = str(model_cfg.get("fusion", "concat" if m_name == "motion_gru_concat" else "film"))
        model = MotionResidualGRU(
            input_dim=int(model_cfg["input_dim"]),
            proj_dim=int(model_cfg["proj_dim"]),
            hidden_size=int(model_cfg["hidden_size"]),
            num_layers=int(model_cfg["num_layers"]),
            motion_embed_dim=int(model_cfg.get("motion_embed_dim", 16)),
            fusion=fusion,  # type: ignore[arg-type]
            dropout=float(model_cfg.get("dropout", 0.0)),
            residual=bool(model_cfg.get("residual", False)),
        )
    else:
        raise ValueError(f"Unsupported checkpoint model_name: {m_name}")

    n_params = count_trainable_parameters(model)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    arrays, _ = load_csi_npz(dataset_path)
    manifest = load_split_manifest(splits_dir / "splits.json")
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))

    noisy_flag = bool(tr_cfg["noisy_history"])
    hist_snr = float(tr_cfg["history_snr_db"]) if noisy_flag else None
    history_mode = "noisy_history" if noisy_flag else "oracle_history"
    horizon = int(tr_cfg["prediction_horizon"])

    eval_buf = VectorizedTrajectorySplit(
        arrays,
        manifest.indices_for(eval_split),
        normalizer,
        history_length=int(tr_cfg["history_length"]),
        prediction_horizon=horizon,
        noisy_history=noisy_flag,
        history_snr_db=hist_snr,
        deterministic_noise=True,
        noise_seed=int(tr_cfg.get("noise_seed", 12345)),
        device=device,
    )
    denorm = DifferentiableDenormalizer(normalizer, half_dim=eval_buf.half_dim).to(device)
    label = method_label if method_label is not None else m_name

    h_pred, h_true, speeds = predict_split_complex(model, eval_buf, denorm, batch_size=256)
    rows = _evaluate_predictions(
        h_pred,
        h_true,
        speeds,
        method_name=label,
        history_mode=history_mode,
        history_snr_db=hist_snr,
        horizon=horizon,
        snr_db_grid=snr_db_grid,
        train_mean_power=normalizer.train_mean_power,
        split_name=eval_split,
    )
    for r in rows:
        r["num_parameters"] = n_params
        r["residual"] = bool(model_cfg.get("residual", False))

    if eval_motion_shuffle and is_motion_model:
        h_pred_shuf, h_true_shuf, speeds_shuf = predict_split_complex(
            model,
            eval_buf,
            denorm,
            batch_size=256,
            shuffle_speed_seed=shuffle_seed,
        )
        shuf_rows = _evaluate_predictions(
            h_pred_shuf,
            h_true_shuf,
            speeds_shuf,
            method_name=f"{label}_shuffled",
            history_mode=history_mode,
            history_snr_db=hist_snr,
            horizon=horizon,
            snr_db_grid=snr_db_grid,
            train_mean_power=normalizer.train_mean_power,
            split_name=eval_split,
        )
        for r in shuf_rows:
            r["num_parameters"] = n_params
            r["residual"] = bool(model_cfg.get("residual", False))
        rows.extend(shuf_rows)

    return rows


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 240,
            "figure.dpi": 150,
        }
    )


def plot_comparison_figures(
    df: pd.DataFrame,
    out_dir: Path,
    prefix: str = "week2_baseline",
) -> tuple[Path, Path]:
    """Generate NMSE and MRT rate comparison figures across available methods."""
    _configure_plot_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    method_styles = {
        "oracle_csi": ("Oracle CSI (B5)", "#111111", "--", "*"),
        "last_csi": ("Last CSI (B0)", "#D55E00", "-", "o"),
        "linear_extrap": ("Linear Extrap", "#CC79A7", ":", "v"),
        "ar2": ("AR(2) Global", "#7F7F7F", "--", "s"),
        "ar8": ("AR(8) Global (L=8)", "#56B4E9", "-", "D"),
        "ar8_speed": ("AR(8) Speed-Cond.", "#009E73", "-.", "^"),
        "csi_gru": ("CSI-only GRU", "#E69F00", "-", "P"),
        "param_matched_csi_gru": ("Param-Matched CSI-GRU (B2)", "#E69F00", "-", "P"),
        "motion_gru_concat": ("Motion-GRU Concat (B3a)", "#CC79A7", "--", "X"),
        "motion_gru_film": ("Motion-GRU FiLM (B3b)", "#0072B2", "-", "h"),
        "motion_gru_film_shuffled": ("Motion-GRU FiLM (Shuffled)", "#D55E00", ":", "x"),
    }
    available = set(df["method"].unique())

    # Figure 1: Overall NMSE vs Horizon under noisy_history (and oracle_history if present)
    has_neural = any(
        m in available for m in ("csi_gru", "param_matched_csi_gru", "motion_gru_film", "motion_gru_concat")
    )
    has_oracle_hist = "oracle_history" in set(df["history_mode"].unique())
    if has_oracle_hist and not has_neural:
        panels = [
            ("oracle_history", "(a) Oracle History (Clean Observations)"),
            ("noisy_history", "(b) Noisy History (SNR = 15 dB, $P_H$-Calibrated)"),
        ]
        methods_nmse = [m for m in ("last_csi", "linear_extrap", "ar2", "ar8", "ar8_speed") if m in available]
    elif "motion_gru_film" in available:
        panels = [
            ("all", "(a) Overall Test NMSE (Noisy Hist. 15 dB)"),
            ("4.0", "(b) Fast Mobility $v$=4.0 m/s (Noisy Hist. 15 dB)"),
        ]
        methods_nmse = [
            m
            for m in (
                "last_csi",
                "ar8",
                "ar8_speed",
                "param_matched_csi_gru",
                "motion_gru_concat",
                "motion_gru_film",
                "motion_gru_film_shuffled",
            )
            if m in available
        ]
    else:
        panels = [
            ("all", "(a) Overall Test NMSE (Noisy Hist. 15 dB)"),
            ("4.0", "(b) Fast Mobility $v$=4.0 m/s (Noisy Hist. 15 dB)"),
        ]
        methods_nmse = [m for m in ("last_csi", "ar2", "ar8", "ar8_speed", "csi_gru") if m in available]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    for ax, (sel, title) in zip(axes, panels):
        if sel in ("oracle_history", "noisy_history"):
            sub = df[
                (df["history_mode"] == sel)
                & (df["speed_mps"] == "all")
                & (df["mrt_snr_ref_db"] == 10.0)
            ]
        else:
            sub = df[
                (df["history_mode"] == "noisy_history")
                & (df["speed_mps"] == sel)
                & (df["mrt_snr_ref_db"] == 10.0)
            ]
        for key in methods_nmse:
            label, color, ls, marker = method_styles[key]
            m_df = sub[sub["method"] == key].sort_values("horizon_ms")
            if m_df.empty:
                continue
            ax.plot(
                m_df["horizon_ms"],
                m_df["nmse_db"],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.0,
                linewidth=2.1,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Prediction horizon $p$ (ms)")
        ax.set_xticks([1, 2, 4])
    axes[0].set_ylabel("Test NMSE (dB) [lower is better]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=min(len(labels), 5),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    nmse_fig = out_dir / f"{prefix}_nmse.png"
    fig.savefig(nmse_fig, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Single-user MRT Rate vs Horizon at SNR_ref = 10 dB (noisy history 15 dB)
    if "motion_gru_film" in available:
        methods_rate = [
            m
            for m in (
                "oracle_csi",
                "last_csi",
                "ar8",
                "param_matched_csi_gru",
                "motion_gru_film",
                "motion_gru_film_shuffled",
            )
            if m in available
        ]
    else:
        methods_rate = [
            m for m in ("oracle_csi", "last_csi", "ar2", "ar8", "ar8_speed", "csi_gru") if m in available
        ]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    for ax, (spd_sel, title) in zip(
        axes,
        [
            ("all", "(a) All Speeds (Noisy Hist. 15 dB, MRT $\\mathrm{SNR}_0$=10 dB)"),
            ("4.0", "(b) Fast Mobility $v$=4.0 m/s (Noisy Hist. 15 dB, $\\mathrm{SNR}_0$=10 dB)"),
        ],
    ):
        sub = df[
            (df["history_mode"] == "noisy_history")
            & (df["speed_mps"] == spd_sel)
            & (df["mrt_snr_ref_db"] == 10.0)
        ]
        for key in methods_rate:
            label, color, ls, marker = method_styles[key]
            m_df = sub[sub["method"] == key].sort_values("horizon_ms")
            if m_df.empty:
                continue
            ax.plot(
                m_df["horizon_ms"],
                m_df["mrt_rate_bps_hz"],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.0,
                linewidth=2.1,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Prediction horizon $p$ (ms)")
        ax.set_xticks([1, 2, 4])
    axes[0].set_ylabel("Single-User MRT Rate (bps/Hz)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=min(len(labels), 6),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    rate_fig = out_dir / f"{prefix}_mrt_rate.png"
    fig.savefig(rate_fig, bbox_inches="tight")
    plt.close(fig)

    return nmse_fig, rate_fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CSI prediction baselines and trained checkpoints.")
    parser.add_argument(
        "--mode",
        choices=("baselines", "run"),
        default="baselines",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/evaluate.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/cdl_full.npz"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/cdl_full_splits_seed42"))
    parser.add_argument("--run-dirs", type=Path, nargs="*", default=None)
    parser.add_argument("--baselines-csv", type=Path, default=None, help="Optional baseline CSV to merge with run results.")
    parser.add_argument("--eval-motion-shuffle", action="store_true", help="Also evaluate Motion-GRU with shuffled trajectory speeds.")
    parser.add_argument("--shuffle-seed", type=int, default=999)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--history-snr-db", type=float, default=15.0)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out-csv", type=Path, default=Path("results/full_baselines.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--figure-prefix", type=str, default="full_baseline")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        eval_cfg = yaml.safe_load(fh).get("evaluation", {})
    horizons = [int(p) for p in eval_cfg.get("horizons", [1, 2, 4])]
    snr_db_grid = [float(s) for s in eval_cfg.get("snr_db_grid", [0.0, 10.0, 20.0])]

    if args.mode == "baselines":
        df = run_nonlearning_baselines(
            dataset_path=args.data,
            splits_dir=args.splits_dir,
            horizons=horizons,
            snr_db_grid=snr_db_grid,
            history_length=args.history_length,
            noisy_history_snr_db=args.history_snr_db,
            eval_split=args.split,
        )
    else:
        if not args.run_dirs:
            parser.error("--run-dirs is required when --mode run.")
        rows: list[dict[str, Any]] = []
        for rdir in args.run_dirs:
            rows.extend(
                evaluate_trained_run(
                    rdir,
                    dataset_path=args.data,
                    splits_dir=args.splits_dir,
                    snr_db_grid=snr_db_grid,
                    eval_split=args.split,
                    eval_motion_shuffle=args.eval_motion_shuffle,
                    shuffle_seed=args.shuffle_seed,
                )
            )
        df = pd.DataFrame(rows)
        if args.baselines_csv is not None and args.baselines_csv.is_file():
            base_df = pd.read_csv(args.baselines_csv)
            df = pd.concat([base_df, df], ignore_index=True)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    nmse_fig, rate_fig = plot_comparison_figures(df, args.figures_dir, prefix=args.figure_prefix)

    summary = df[(df["speed_mps"] == "all") & (df["mrt_snr_ref_db"] == 10.0)][
        ["history_mode", "horizon_ms", "method", "nmse_db", "mrt_rate_bps_hz", "oracle_rate_bps_hz", "rate_gap_bps_hz"]
    ]
    print(summary.to_string(index=False))
    print(f"\nSaved CSV: {args.out_csv}")
    print(f"Saved figures:\n  - {nmse_fig}\n  - {rate_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
