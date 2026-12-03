"""Validate physical continuity, temporal autocorrelation, and speed statistics.

Implements the Week 1 Go/No-Go gate for Level A Sionna CDL MISO-OFDM sequences:
1. Checks tensor schema, dtypes, finite values, trajectory uniqueness, and velocity consistency.
2. Computes normalized temporal autocorrelation ``|R(Delta)|`` across lags and speeds
   against the theoretical 2D isotropic Jakes reference ``|J_0(2*pi*f_D*Delta_t)|``.
3. Evaluates ``Last CSI`` aging NMSE across prediction horizons ``p = 1, 2, 4`` ms.
4. Generates diagnostic figures:
   - ``results/figures/temporal_correlation.png``
   - ``results/figures/single_trajectory_csi.png``
5. Writes machine-readable validation metrics JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import load_csi_npz

SPEED_OF_LIGHT = 299_792_458.0


def resolve_dataset_path(data_arg: Path) -> Path:
    """Resolve an ``.npz`` file path or locate an ``.npz`` inside a directory."""
    if data_arg.is_file():
        return data_arg
    if data_arg.is_dir():
        for preferred in ("cdl_smoke.npz", "cdl_full.npz"):
            cand = data_arg / preferred
            if cand.is_file():
                return cand
        npz_files = sorted(data_arg.glob("*.npz"))
        if npz_files:
            return npz_files[0]
    raise FileNotFoundError(f"Could not find an .npz dataset at: {data_arg}")


def compute_temporal_autocorrelation(
    h_subset: np.ndarray,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized temporal autocorrelation magnitude and real part.

    Parameters
    ----------
    h_subset:
        Complex CSI array of shape ``[N_s, T, F, Nt]``.
    max_lag:
        Maximum lag in time steps (inclusive).

    Returns
    -------
    corr_mag:
        ``float64 [max_lag + 1]``, ``|E[h(t) h*(t+lag)]| / sqrt(E|h(t)|^2 E|h(t+lag)|^2)``.
    corr_real:
        ``float64 [max_lag + 1]``, ``Re(E[h(t) h*(t+lag)]) / sqrt(E|h(t)|^2 E|h(t+lag)|^2)``.
    """
    h = np.asarray(h_subset, dtype=np.complex128)
    T = h.shape[1]
    if max_lag >= T:
        raise ValueError(f"max_lag={max_lag} must be strictly less than trajectory length T={T}")

    corr_mag = np.empty(max_lag + 1, dtype=np.float64)
    corr_real = np.empty(max_lag + 1, dtype=np.float64)
    corr_mag[0] = 1.0
    corr_real[0] = 1.0

    for lag in range(1, max_lag + 1):
        h0 = h[:, :-lag]
        h1 = h[:, lag:]
        num = np.mean(h0 * np.conj(h1))
        p0 = np.mean(np.abs(h0) ** 2)
        p1 = np.mean(np.abs(h1) ** 2)
        den = math.sqrt(float(p0 * p1)) + 1e-15
        corr_mag[lag] = float(abs(num) / den)
        corr_real[lag] = float(np.real(num) / den)
    return corr_mag, corr_real


def compute_frequency_correlation(h_all: np.ndarray) -> np.ndarray:
    """Compute normalized cross-subcarrier correlation magnitude vs subcarrier offset."""
    h = np.asarray(h_all, dtype=np.complex128)
    F = h.shape[2]
    corr = np.empty(F, dtype=np.float64)
    corr[0] = 1.0
    for df in range(1, F):
        h0 = h[:, :, :-df, :]
        h1 = h[:, :, df:, :]
        num = np.mean(h0 * np.conj(h1))
        den = math.sqrt(float(np.mean(np.abs(h0) ** 2) * np.mean(np.abs(h1) ** 2))) + 1e-15
        corr[df] = float(abs(num) / den)
    return corr


def compute_last_csi_nmse(
    h_subset: np.ndarray,
    horizons: tuple[int, ...] = (1, 2, 4),
    history_window: int = 8,
) -> dict[str, dict[str, float]]:
    """Compute Last-CSI persistence NMSE (linear & dB) aligned to history window ``L``."""
    h = np.asarray(h_subset, dtype=np.complex128)
    results: dict[str, dict[str, float]] = {}
    start_t = history_window - 1
    for p in horizons:
        h_last = h[:, start_t:-p]
        h_true = h[:, start_t + p :]
        err_pow = float(np.sum(np.abs(h_last - h_true) ** 2))
        sig_pow = float(np.sum(np.abs(h_true) ** 2))
        nmse = err_pow / max(sig_pow, 1e-15)
        nmse_db = 10.0 * math.log10(max(nmse, 1e-15))
        results[str(p)] = {
            "nmse_linear": round(nmse, 6),
            "nmse_db": round(nmse_db, 3),
        }
    return results


def check_trajectory_uniqueness(h_all: np.ndarray) -> dict[str, Any]:
    """Check that all trajectories in ``H`` are pairwise distinct."""
    N = h_all.shape[0]
    flat = h_all.reshape(N, -1)
    # Use real/imag stacked matrix for fast pairwise squared L2 distance on moderate N
    feats = np.concatenate([flat.real, flat.imag], axis=1).astype(np.float64)
    norms_sq = np.sum(feats**2, axis=1)
    # Compute pairwise squared distances with numerical clamping
    dist_sq = norms_sq[:, None] + norms_sq[None, :] - 2.0 * (feats @ feats.T)
    np.fill_diagonal(dist_sq, np.inf)
    min_dist = float(np.sqrt(max(float(np.min(dist_sq)), 0.0)))
    mean_norm = float(np.mean(np.sqrt(norms_sq)))
    rel_min_dist = min_dist / max(mean_norm, 1e-12)
    return {
        "num_trajectories": int(N),
        "min_pairwise_l2": round(min_dist, 6),
        "relative_min_pairwise_l2": round(rel_min_dist, 6),
        "all_distinct": bool(rel_min_dist > 1e-3),
    }


def validate_dataset(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    max_lag: int = 24,
) -> dict[str, Any]:
    """Run all Week 1 physical continuity, schema, and statistical checks."""
    required = ("H", "velocity", "trajectory_id", "scenario_id")
    missing = [k for k in required if k not in arrays]
    if missing:
        raise KeyError(f"Dataset missing required arrays: {missing}")

    H = arrays["H"]
    velocity = arrays["velocity"]
    trajectory_id = arrays["trajectory_id"]
    scenario_id = arrays["scenario_id"]

    if H.ndim != 4:
        raise ValueError(f"Expected 4D H [N, T, F, Nt], got shape {H.shape}")
    N, T, F, Nt = H.shape

    ch_cfg = metadata.get("channel_config", {})
    fc_hz = float(ch_cfg.get("carrier_frequency_hz", 3.5e9))
    dt_ms = float(ch_cfg.get("sampling_period_ms", 1.0))
    dt_s = dt_ms * 1e-3

    # Derive speed from velocity and verify consistency with stored 'speed' if present
    vel_norm_t = np.linalg.norm(velocity, axis=-1)  # [N, T]
    vel_const_err = float(np.max(np.abs(velocity - velocity[:, :1, :])))
    speeds_from_vel = vel_norm_t[:, 0]
    if "speed" in arrays:
        speed_stored = arrays["speed"].astype(np.float64)
        speed_consistency_err = float(np.max(np.abs(speeds_from_vel - speed_stored)))
        speed_labels = np.round(speed_stored, 4)
    else:
        speed_consistency_err = 0.0
        speed_labels = np.round(speeds_from_vel, 4)

    has_nan_inf = bool(
        not np.isfinite(H.real).all()
        or not np.isfinite(H.imag).all()
        or not np.isfinite(velocity).all()
    )
    unique_ids = bool(np.unique(trajectory_id).size == N)
    uniqueness = check_trajectory_uniqueness(H)

    schema_checks = {
        "H_shape": [int(N), int(T), int(F), int(Nt)],
        "H_dtype": str(H.dtype),
        "velocity_shape": list(velocity.shape),
        "velocity_dtype": str(velocity.dtype),
        "trajectory_id_dtype": str(trajectory_id.dtype),
        "scenario_id_dtype": str(scenario_id.dtype),
        "has_nan_or_inf": has_nan_inf,
        "unique_trajectory_ids": unique_ids,
        "velocity_temporal_constancy_max_err": round(vel_const_err, 8),
        "speed_velocity_norm_max_err": round(speed_consistency_err, 8),
        "schema_valid": bool(
            H.dtype == np.complex64
            and velocity.dtype == np.float32
            and velocity.shape == (N, T, 2)
            and trajectory_id.dtype == np.int64
            and scenario_id.dtype == np.int64
            and not has_nan_inf
            and unique_ids
            and vel_const_err < 1e-6
            and speed_consistency_err < 1e-4
        ),
    }

    # Per-trajectory power distribution
    traj_power = np.mean(np.abs(H.astype(np.complex128)) ** 2, axis=(1, 2, 3))
    power_stats = {
        "mean_power": round(float(np.mean(traj_power)), 6),
        "std_power": round(float(np.std(traj_power)), 6),
        "min_power": round(float(np.min(traj_power)), 6),
        "max_power": round(float(np.max(traj_power)), 6),
    }

    # Cross-subcarrier correlation
    freq_corr = compute_frequency_correlation(H)

    # Per-speed temporal autocorrelation & Last-CSI NMSE
    unique_speeds = sorted(float(v) for v in np.unique(speed_labels))
    lags = np.arange(max_lag + 1, dtype=np.int64)
    per_speed: dict[str, Any] = {}

    for v in unique_speeds:
        mask = np.isclose(speed_labels, v, atol=1e-4)
        h_v = H[mask]
        corr_mag, corr_real = compute_temporal_autocorrelation(h_v, max_lag=max_lag)
        f_d = v * fc_hz / SPEED_OF_LIGHT
        jakes_abs = np.abs(j0(2.0 * math.pi * f_d * (lags * dt_s)))
        last_csi = compute_last_csi_nmse(h_v, horizons=(1, 2, 4), history_window=8)
        per_speed[f"{v:.1f}"] = {
            "speed_mps": v,
            "num_trajectories": int(np.sum(mask)),
            "max_doppler_hz": round(f_d, 4),
            "coherence_time_approx_ms": round(0.423 / max(f_d, 1e-9) * 1e3, 3),
            "corr_mag": [round(float(x), 6) for x in corr_mag],
            "corr_real": [round(float(x), 6) for x in corr_real],
            "jakes_abs": [round(float(x), 6) for x in jakes_abs],
            "last_csi_nmse": last_csi,
        }

    # Week 1 Go/No-Go gate assertions
    speed_keys = [f"{v:.1f}" for v in unique_speeds]
    lag4_vals = [per_speed[k]["corr_mag"][4] for k in speed_keys]
    lag8_vals = [per_speed[k]["corr_mag"][8] for k in speed_keys]
    slowest_lag1 = per_speed[speed_keys[0]]["corr_mag"][1]
    fastest_curve = per_speed[speed_keys[-1]]["corr_mag"]

    gates = {
        "schema_and_finite": schema_checks["schema_valid"],
        "trajectories_distinct": uniqueness["all_distinct"],
        "slowest_speed_lag1_gt_0.99": bool(slowest_lag1 > 0.99),
        "strict_speed_monotonic_lag4": bool(
            all(lag4_vals[i] > lag4_vals[i + 1] for i in range(len(lag4_vals) - 1))
        ),
        "strict_speed_monotonic_lag8": bool(
            all(lag8_vals[i] > lag8_vals[i + 1] for i in range(len(lag8_vals) - 1))
        ),
        "fastest_speed_initial_lag_decay": bool(
            fastest_curve[0] > fastest_curve[1] > fastest_curve[2] > fastest_curve[4] > fastest_curve[8]
        ),
    }
    gates["week1_go_no_go_passed"] = all(gates.values())

    return {
        "carrier_frequency_hz": fc_hz,
        "sampling_period_ms": dt_ms,
        "max_lag": int(max_lag),
        "schema": schema_checks,
        "uniqueness": uniqueness,
        "power_stats": power_stats,
        "freq_corr_edge_to_edge": round(float(freq_corr[-1]), 6),
        "freq_corr_curve": [round(float(x), 6) for x in freq_corr],
        "per_speed": per_speed,
        "gates": gates,
    }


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


def plot_temporal_correlation(
    summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot temporal autocorrelation decay and Last-CSI aging NMSE across speeds."""
    _configure_plot_style()
    palette = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
    markers = ["o", "s", "^", "D", "v"]

    dt_ms = float(summary["sampling_period_ms"])
    max_lag = int(summary["max_lag"])
    lag_ms = np.arange(max_lag + 1) * dt_ms
    speed_entries = list(summary["per_speed"].values())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel A: Temporal autocorrelation |R(Delta)| vs lag (ms)
    for idx, entry in enumerate(speed_entries):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        v = entry["speed_mps"]
        fd = entry["max_doppler_hz"]
        corr = np.asarray(entry["corr_mag"])
        jakes = np.asarray(entry["jakes_abs"])

        ax1.plot(
            lag_ms,
            corr,
            color=color,
            marker=marker,
            markersize=4.2,
            markevery=2,
            linewidth=2.0,
            label=f"CDL-C: v={v:.1f} m/s ($f_D$={fd:.1f} Hz)",
        )
        ax1.plot(
            lag_ms,
            jakes,
            color=color,
            linestyle="--",
            linewidth=1.1,
            alpha=0.65,
        )

    # Mark target prediction horizons p = 1, 2, 4 ms
    ax1.axvspan(1.0 * dt_ms, 4.0 * dt_ms, color="#D9E6F2", alpha=0.28, zorder=0)
    for p in (1, 2, 4):
        ax1.axvline(p * dt_ms, color="#555555", linestyle=":", linewidth=0.95, alpha=0.75)
    ax1.annotate(
        "Target horizons\np = 1, 2, 4 ms",
        xy=(4.0 * dt_ms, 0.56),
        xytext=(0.7 * dt_ms, 0.53),
        fontsize=8.3,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFFFF", "edgecolor": "#BBBBBB", "alpha": 0.94},
    )
    ax1.plot([], [], color="#444444", linestyle="--", linewidth=1.1, label="Jakes ref. $|J_0(2\\pi f_D \\Delta t)|$")

    ax1.set_title("(a) Temporal Autocorrelation vs. Lag (3.5 GHz, CDL-C)")
    ax1.set_xlabel("Time lag $\\Delta t$ (ms)")
    ax1.set_ylabel("Normalized autocorrelation $|R(\\Delta t)|$")
    ax1.set_xlim(0, max_lag * dt_ms)
    ax1.set_ylim(0.0, 1.04)
    # Place legend below panel (a) so the v=4.0 m/s first-zero valley around 8-9 ms is never occluded
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.2,
    )

    # Panel B: Last-CSI aging NMSE (dB) vs prediction horizon
    horizons = np.array([1, 2, 4], dtype=np.float64)
    for idx, entry in enumerate(speed_entries):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        v = entry["speed_mps"]
        nmse_db = [entry["last_csi_nmse"][str(int(p))]["nmse_db"] for p in horizons]
        ax2.plot(
            horizons * dt_ms,
            nmse_db,
            color=color,
            marker=marker,
            markersize=6.0,
            linewidth=2.0,
            label=f"v={v:.1f} m/s",
        )

    ax2.set_title("(b) Channel Aging: Last-CSI Baseline NMSE")
    ax2.set_xlabel("Prediction horizon $p$ (ms)")
    ax2.set_ylabel("Last-CSI NMSE (dB)")
    ax2.set_xticks(horizons * dt_ms)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.4,
    )

    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_single_trajectory_csi(
    arrays: dict[str, np.ndarray],
    summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot Re/Im/|h| of a single complex trajectory and multi-speed fading comparison."""
    _configure_plot_style()
    H = arrays["H"]  # [N, T, F, Nt]
    speeds = arrays["speed"] if "speed" in arrays else np.linalg.norm(arrays["velocity"][:, 0, :], axis=-1)
    dt_ms = float(summary["sampling_period_ms"])
    t_ms = np.arange(H.shape[1]) * dt_ms

    # Pick first trajectory with speed == 2.0 m/s (or closest available)
    unique_speeds = sorted(float(v) for v in np.unique(np.round(speeds, 4)))
    focus_speed = 2.0 if any(abs(v - 2.0) < 1e-3 for v in unique_speeds) else unique_speeds[len(unique_speeds) // 2]
    focus_idx = int(np.where(np.isclose(speeds, focus_speed, atol=1e-3))[0][0])
    h_single = H[focus_idx, :, 0, 0]  # subcarrier 0, BS antenna 0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.4), sharex=True)

    # Top panel: Re(h), Im(h), and |h| of one trajectory
    ax1.plot(t_ms, h_single.real, color="#0072B2", linewidth=1.8, label="Re$(h(t))$")
    ax1.plot(t_ms, h_single.imag, color="#E69F00", linewidth=1.8, linestyle="--", label="Im$(h(t))$")
    ax1.plot(t_ms, np.abs(h_single), color="#111111", linewidth=2.2, label="Magnitude $|h(t)|$")
    ax1.axhline(0.0, color="#888888", linewidth=0.8, alpha=0.6)
    y_min1 = float(min(h_single.real.min(), h_single.imag.min()))
    y_max1 = float(np.abs(h_single).max())
    y_span1 = max(y_max1 - y_min1, 1e-3)
    ax1.set_ylim(y_min1 - 0.12 * y_span1, y_max1 + 0.28 * y_span1)
    ax1.set_title(
        f"(a) Single Complex CSI Sequence (Trajectory #{focus_idx}, v={focus_speed:.1f} m/s, SC 0, BS Ant 0)"
    )
    ax1.set_ylabel("Channel coefficient")
    ax1.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.94)

    # Bottom panel: |h(t)| comparison across representative trajectories at each speed
    palette = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
    for idx, v in enumerate(unique_speeds):
        traj_i = int(np.where(np.isclose(speeds, v, atol=1e-3))[0][0])
        mag = np.abs(H[traj_i, :, 0, 0])
        ax2.plot(
            t_ms,
            mag,
            color=palette[idx % len(palette)],
            linewidth=1.8,
            label=f"v={v:.1f} m/s (traj #{traj_i})",
        )

    ax2.set_title("(b) Channel Magnitude $|h(t)|$ Evolution Across Mobility Speeds (SC 0, BS Ant 0)")
    ax2.set_xlabel("Time $t$ (ms)")
    ax2.set_ylabel("Magnitude $|h(t)|$")
    ax2.set_xlim(0.0, t_ms[-1])
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate Level A Sionna CDL sequences and generate Week 1 diagnostic figures."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/cdl_smoke.npz"),
        help="Path to .npz dataset or directory containing .npz dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/figures"),
        help="Output directory for diagnostic figures.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("results/week1_validation_summary.json"),
        help="Path to write JSON validation summary.",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=24,
        help="Maximum time lag (in steps) for temporal autocorrelation.",
    )
    args = parser.parse_args()

    dataset_path = resolve_dataset_path(args.data)
    arrays, metadata = load_csi_npz(dataset_path)
    summary = validate_dataset(arrays, metadata, max_lag=args.max_lag)
    summary["dataset_path"] = str(dataset_path)
    summary["metadata"] = metadata

    corr_fig = plot_temporal_correlation(summary, args.out_dir / "temporal_correlation.png")
    traj_fig = plot_single_trajectory_csi(arrays, summary, args.out_dir / "single_trajectory_csi.png")
    summary["figures"] = {
        "temporal_correlation": str(corr_fig),
        "single_trajectory_csi": str(traj_fig),
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Print concise validation report
    print(f"Validated dataset: {dataset_path}")
    print(
        f"Shape: {summary['schema']['H_shape']} ({summary['schema']['H_dtype']}), "
        f"Mean power: {summary['power_stats']['mean_power']:.4f}, "
        f"Freq corr (SC0-SC15): {summary['freq_corr_edge_to_edge']:.4f}"
    )
    print("\nSpeed | Trajs | f_D (Hz) | |R(1)|  | |R(2)|  | |R(4)|  | |R(8)|  | LastCSI p=1/2/4 (dB)")
    print("-" * 88)
    for entry in summary["per_speed"].values():
        c = entry["corr_mag"]
        lc = entry["last_csi_nmse"]
        print(
            f"{entry['speed_mps']:4.1f}  | {entry['num_trajectories']:5d} | {entry['max_doppler_hz']:8.2f} | "
            f"{c[1]:7.4f} | {c[2]:7.4f} | {c[4]:7.4f} | {c[8]:7.4f} | "
            f"{lc['1']['nmse_db']:6.2f} / {lc['2']['nmse_db']:6.2f} / {lc['4']['nmse_db']:6.2f}"
        )
    print("\nWeek 1 Go/No-Go Gates:")
    for k, v in summary["gates"].items():
        print(f"  - {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nSaved figures:\n  - {corr_fig}\n  - {traj_fig}")
    print(f"Saved summary: {args.summary_json}")

    return 0 if summary["gates"]["week1_go_no_go_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
