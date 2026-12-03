"""Evaluate non-learning baselines (Week 2) and trained predictors (Week 3+) on NMSE & MRT rate.

Week 2 baseline example::

    python scripts/05_evaluate.py --mode baselines --data data/cdl_smoke.npz --splits-dir data/cdl_smoke_splits_seed42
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
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.dataset import CSISequenceDataset
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import load_split_manifest, verify_no_split_overlap
from motion_csi.evaluation.beamforming import evaluate_mrt_beamforming
from motion_csi.evaluation.nmse import compute_nmse
from motion_csi.models.linear_ar import ComplexARPredictor, LinearExtrapolationPredictor
from motion_csi.models.persistence import LastCSIPredictor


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
) -> list[dict[str, Any]]:
    """Compute overall and per-speed NMSE + MRT rate rows for one predictor."""
    rows: list[dict[str, Any]] = []
    rounded_speeds = np.round(speeds.astype(np.float64), 4)
    speed_groups: list[tuple[str, np.ndarray]] = [("all", np.ones(len(speeds), dtype=bool))]
    for v in sorted(float(x) for x in np.unique(rounded_speeds)):
        speed_groups.append((f"{v:.1f}", np.isclose(rounded_speeds, v, atol=1e-4)))

    for speed_label, mask in speed_groups:
        pred_s = h_pred[mask]
        true_s = h_true[mask]
        nmse_res = (
            {"nmse_linear": 0.0, "nmse_db": float("-inf")}
            if method_name == "oracle_csi"
            else compute_nmse(pred_s, true_s)
        )

        for snr_db in snr_db_grid:
            mrt = evaluate_mrt_beamforming(
                pred_s,
                true_s,
                snr_ref_db=snr_db,
                train_mean_power=train_mean_power,
            )
            if mrt["max_pointwise_oracle_violation"] > 1e-6:
                raise RuntimeError(
                    f"Oracle MRT bound violated by {mrt['max_pointwise_oracle_violation']:.3e} "
                    f"for method={method_name}, speed={speed_label}, p={horizon}, snr={snr_db}"
                )
            rows.append(
                {
                    "split": split_name,
                    "history_mode": history_mode,
                    "history_snr_db": np.nan if history_snr_db is None else float(history_snr_db),
                    "method": method_name,
                    "horizon_ms": int(horizon),
                    "speed_mps": speed_label,
                    "num_windows": int(np.sum(mask)),
                    "nmse_linear": round(nmse_res["nmse_linear"], 6),
                    "nmse_db": (
                        np.nan
                        if not np.isfinite(nmse_res["nmse_db"])
                        else round(nmse_res["nmse_db"], 4)
                    ),
                    "mrt_snr_ref_db": float(snr_db),
                    "mrt_rho": round(mrt["rho"], 6),
                    "mrt_rate_bps_hz": round(mrt["rate_bps_hz"], 6),
                    "oracle_rate_bps_hz": round(mrt["oracle_rate_bps_hz"], 6),
                    "rate_gap_bps_hz": round(mrt["rate_gap_bps_hz"], 6),
                    "normalized_bf_gain": round(mrt["normalized_bf_gain"], 6),
                }
            )
    return rows


def run_week2_baselines(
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
    """Evaluate B0 (Last CSI), B1 (Linear Extrap & AR(2)), and B5 (Oracle CSI)."""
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

            h_hist_tr, h_tgt_tr, spd_tr, _ = train_ds.get_complex_windows()
            h_hist_ev, h_tgt_ev, spd_ev, _ = eval_ds.get_complex_windows()

            # Fit AR(2) strictly on train trajectories
            ar2 = ComplexARPredictor(order=2, ridge_lambda=ridge_lambda, speed_conditioned=False)
            ar2.fit(h_hist_tr, h_tgt_tr)

            # Fit speed-conditioned AR(2) strictly on train trajectories (classical motion reference)
            ar2_spd = ComplexARPredictor(order=2, ridge_lambda=ridge_lambda, speed_conditioned=True)
            ar2_spd.fit(h_hist_tr, h_tgt_tr, speeds_train=spd_tr)

            predictions = {
                "oracle_csi": h_tgt_ev,
                "last_csi": last_csi.predict(h_hist_ev, horizon=p),
                "linear_extrap": lin_extrap.predict(h_hist_ev, horizon=p),
                "ar2": ar2.predict(h_hist_ev, horizon=p),
                "ar2_speed": ar2_spd.predict(h_hist_ev, speeds=spd_ev, horizon=p),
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


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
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


def plot_week2_baselines(df: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    """Generate Week 2 baseline NMSE and MRT rate diagnostic plots."""
    _configure_plot_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    method_styles = {
        "oracle_csi": ("Oracle CSI (B5)", "#111111", "--", "*"),
        "last_csi": ("Last CSI (B0)", "#D55E00", "-", "o"),
        "linear_extrap": ("Linear Extrap", "#CC79A7", ":", "v"),
        "ar2": ("AR(2) Global (B1)", "#0072B2", "-", "s"),
        "ar2_speed": ("AR(2) Speed-Cond.", "#009E73", "-.", "^"),
    }

    # Figure 1: Overall NMSE (dB) vs Horizon under oracle_history vs noisy_history (15 dB)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    for ax, (mode, title) in zip(
        axes,
        [
            ("oracle_history", "(a) Oracle History (Clean Observations)"),
            ("noisy_history", "(b) Noisy History (SNR = 15 dB, $P_H$-Calibrated)"),
        ],
    ):
        sub = df[
            (df["history_mode"] == mode)
            & (df["speed_mps"] == "all")
            & (df["mrt_snr_ref_db"] == 10.0)
        ]
        for key in ("last_csi", "linear_extrap", "ar2", "ar2_speed"):
            label, color, ls, marker = method_styles[key]
            m_df = sub[sub["method"] == key].sort_values("horizon_ms")
            ax.plot(
                m_df["horizon_ms"],
                m_df["nmse_db"],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.0,
                linewidth=2.0,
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
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    nmse_fig = out_dir / "week2_baseline_nmse.png"
    fig.savefig(nmse_fig, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: MRT Achievable Rate vs Horizon at SNR_ref = 10 dB (noisy history 15 dB)
    # Left: Overall across speeds; Right: High-mobility v = 4.0 m/s
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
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
        for key in ("oracle_csi", "last_csi", "linear_extrap", "ar2", "ar2_speed"):
            label, color, ls, marker = method_styles[key]
            m_df = sub[sub["method"] == key].sort_values("horizon_ms")
            ax.plot(
                m_df["horizon_ms"],
                m_df["mrt_rate_bps_hz"],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.0,
                linewidth=2.0,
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
        bbox_to_anchor=(0.5, -0.04),
        ncol=5,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    rate_fig = out_dir / "week2_baseline_mrt_rate.png"
    fig.savefig(rate_fig, bbox_inches="tight")
    plt.close(fig)

    return nmse_fig, rate_fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CSI prediction baselines on NMSE and MRT rate.")
    parser.add_argument(
        "--mode",
        choices=("baselines",),
        default="baselines",
        help="Evaluation mode ('baselines' for Week 2 non-learning evaluation).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluate.yaml"),
        help="Evaluation YAML config.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/cdl_smoke.npz"),
        help="Path to .npz dataset.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/cdl_smoke_splits_seed42"),
        help="Directory containing splits.json and normalizer.json.",
    )
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--history-snr-db", type=float, default=15.0)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/week2_baselines.csv"),
        help="Output CSV path for baseline metrics.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Output directory for baseline plots.",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        eval_cfg = yaml.safe_load(fh).get("evaluation", {})
    horizons = [int(p) for p in eval_cfg.get("horizons", [1, 2, 4])]
    snr_db_grid = [float(s) for s in eval_cfg.get("snr_db_grid", [0.0, 10.0, 20.0])]

    df = run_week2_baselines(
        dataset_path=args.data,
        splits_dir=args.splits_dir,
        horizons=horizons,
        snr_db_grid=snr_db_grid,
        history_length=args.history_length,
        noisy_history_snr_db=args.history_snr_db,
        eval_split=args.split,
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    nmse_fig, rate_fig = plot_week2_baselines(df, args.figures_dir)

    # Print crisp summary at MRT SNR_ref = 10 dB across overall speeds
    summary = df[(df["speed_mps"] == "all") & (df["mrt_snr_ref_db"] == 10.0)][
        ["history_mode", "horizon_ms", "method", "nmse_db", "mrt_rate_bps_hz", "oracle_rate_bps_hz", "rate_gap_bps_hz"]
    ]
    print(summary.to_string(index=False))
    print(f"\nSaved baseline CSV: {args.out_csv}")
    print(f"Saved baseline figures:\n  - {nmse_fig}\n  - {rate_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
