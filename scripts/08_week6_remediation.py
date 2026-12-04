"""Pre-Week-7 reviewer-proofing fixes:
1. Stabilized GPU/CPU latency benchmark (300 warmup + 2000 interleaved iters, p50/mean/p95).
2. Continuous-speed + bounded_film=True diagnostic-to-cure control experiment for held-out speed.

Preserves frozen Tables I, II, IV (discrete 4-speed mainline) 100% untouched.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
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

from motion_csi.channel.ofdm_adapter import load_csi_npz, save_csi_npz
from motion_csi.channel.sionna_cdl import (
    CDLChannelConfig,
    SionnaCDLGenerator,
    _derive_batch_seed,
    resolve_device,
    sample_horizontal_velocities,
)
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import load_split_manifest
from motion_csi.evaluation.beamforming import calibrate_mrt_rho, design_mrt_precoder
from motion_csi.evaluation.complexity import profile_model_suite
from motion_csi.models.gru import count_trainable_parameters
from motion_csi.models.motion_residual_gru import (
    MotionResidualGRU,
    build_param_matched_csi_gru,
)
from motion_csi.training.losses import DifferentiableDenormalizer
from motion_csi.training.trainer import (
    TrainConfig,
    VectorizedTrajectorySplit,
    predict_split_complex,
    train_model,
)

CONT_REGIMES: list[tuple[str, int, float, int]] = [
    ("L8_snr15", 8, 15.0, 4),
    ("L2_snr5", 2, 5.0, 4),
]


def generate_continuous_speed_dataset(
    mode: str,
    *,
    num_trajectories: int = 2550,
    seed: int,
    out_path: Path,
    batch_size: int = 128,
) -> Path:
    """Generate offline continuous-speed CDL-C dataset (2100 train + 450 val)."""
    if out_path.is_file():
        print(f"SKIP continuous dataset (exists): {out_path}", flush=True)
        return out_path

    rng = np.random.default_rng(seed)
    if mode == "interp":
        # v ~ Uniform([0.5, 1.75] U [2.25, 4.0]), carving out [1.75, 2.25] around unseen 2.0 m/s
        w_low = 1.75 - 0.50  # 1.25
        w_high = 4.00 - 2.25  # 1.75
        u = rng.uniform(0.0, w_low + w_high, size=num_trajectories)
        speeds = np.where(u < w_low, 0.50 + u, 2.25 + (u - w_low)).astype(np.float32)
        desc = "Uniform([0.5, 1.75] U [2.25, 4.0]) m/s (carved out [1.75, 2.25] around unseen 2.0 m/s)"
    elif mode == "extrap":
        # v ~ Uniform[0.5, 2.5] m/s, testing unseen high-speed 4.0 m/s
        speeds = rng.uniform(0.50, 2.50, size=num_trajectories).astype(np.float32)
        desc = "Uniform[0.5, 2.5] m/s (unseen high-speed 4.0 m/s extrapolation)"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    cfg = CDLChannelConfig(
        model="CDL-C",
        delay_spread_ns=300.0,
        carrier_frequency_hz=3.5e9,
        subcarrier_spacing_hz=30.0e3,
        num_bs_antennas=8,
        num_ue_antennas=1,
        num_subcarriers=16,
        subcarrier_stride=1,
        sampling_period_ms=1.0,
        trajectory_length=64,
        normalize_ofdm_grid=False,
    )
    device = resolve_device("auto")
    gen = SionnaCDLGenerator(cfg, device=device)
    # Use a strictly independent seed for horizontal heading so heading is uncorrelated with speed!
    vel_3d, heading_rad = sample_horizontal_velocities(speeds, seed=seed + 7777)
    corr_sh = float(abs(np.corrcoef(speeds.astype(np.float64), heading_rad.astype(np.float64))[0, 1]))
    if corr_sh > 0.08:
        raise RuntimeError(f"Spurious speed-heading correlation detected: |r|={corr_sh:.4f}")

    t0 = time.perf_counter()
    h_all = np.empty((num_trajectories, 64, 16, 8), dtype=np.complex64)
    for b_idx, start in enumerate(range(0, num_trajectories, batch_size)):
        end = min(start + batch_size, num_trajectories)
        b_seed = _derive_batch_seed(seed, b_idx)
        h_batch = gen.generate_ofdm_batch(vel_3d[start:end], seed=b_seed)
        h_all[start:end] = h_batch.detach().cpu().numpy().astype(np.complex64, copy=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    vel_2d = np.broadcast_to(vel_3d[:, None, :2], (num_trajectories, 64, 2)).astype(np.float32, copy=True)
    arrays = {
        "H": h_all,
        "velocity": vel_2d,
        "speed": speeds,
        "heading_rad": heading_rad,
        "trajectory_id": np.arange(num_trajectories, dtype=np.int64),
        "scenario_id": np.full(num_trajectories, cfg.scenario_id, dtype=np.int64),
        "subcarrier_frequencies_hz": gen.frequencies.detach().cpu().numpy().astype(np.float32),
        "timestamps_ms": np.arange(64, dtype=np.float32),
    }
    meta = {
        "schema_version": "1.0",
        "level": "Level-A-Continuous-Speed",
        "mode": mode,
        "speed_distribution": desc,
        "seed": seed,
        "num_trajectories": num_trajectories,
        "generation_seconds": round(elapsed, 4),
        "channel_config": cfg.to_dict(),
    }
    save_csi_npz(out_path, arrays, metadata=meta, compressed=False)
    print(f"Generated {out_path} ({num_trajectories} trajs, {desc}) in {elapsed:.2f}s", flush=True)
    return out_path


def cont_run_dir(mode: str, model_key: str, hist_len: int, snr_db: float, horizon: int) -> Path:
    snr_int = int(round(snr_db))
    return Path("runs") / f"w6_cont_{mode}_{model_key}_snr{snr_int}_L{hist_len}_p{horizon}_s42"


def build_cont_model(model_key: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    if model_key == "pm_csi_gru":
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
    if model_key == "bounded_film":
        cfg = {
            "model_name": "motion_gru_film_bounded",
            "input_dim": 256,
            "proj_dim": 64,
            "hidden_size": 64,
            "num_layers": 1,
            "motion_embed_dim": 16,
            "fusion": "film",
            "bounded_film": True,
            "dropout": 0.0,
            "residual": False,
        }
        return MotionResidualGRU(fusion="film", residual=False, bounded_film=True), cfg
    raise ValueError(f"Unknown model_key: {model_key}")


def train_continuous_models(mode: str) -> None:
    cont_path = Path(f"data/cdl_cont_speed_{mode}.npz")
    arrays, _ = load_csi_npz(cont_path)
    N = int(arrays["H"].shape[0])
    assert N == 2550, f"Expected 2550 trajectories (2100 train + 450 val), got {N}"

    # Deterministic 2100 train / 450 val split on the continuous-speed dataset
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    train_idx = np.sort(perm[:2100])
    val_idx = np.sort(perm[2100:])
    normalizer = ChannelNormalizer.fit(arrays["H"][train_idx], arrays["speed"][train_idx])

    norm_path = Path(f"data/cdl_cont_speed_{mode}_normalizer.json")
    normalizer.save_json(norm_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for _, hist_len, snr_db, p in CONT_REGIMES:
        for model_key in ("pm_csi_gru", "bounded_film"):
            rdir = cont_run_dir(mode, model_key, hist_len, snr_db, p)
            if (rdir / "best.pt").is_file() and (rdir / "summary.json").is_file():
                print(f"SKIP (exists): {rdir}", flush=True)
                continue

            print(
                f"TRAIN cont-{mode} {model_key} | SNR={snr_db:.0f} dB | L={hist_len} | p={p} -> {rdir}",
                flush=True,
            )
            train_buf = VectorizedTrajectorySplit(
                arrays, train_idx, normalizer,
                history_length=hist_len, prediction_horizon=p,
                noisy_history=True, history_snr_db=snr_db,
                deterministic_noise=False, noise_seed=12345, device=device,
            )
            val_buf = VectorizedTrajectorySplit(
                arrays, val_idx, normalizer,
                history_length=hist_len, prediction_horizon=p,
                noisy_history=True, history_snr_db=snr_db,
                deterministic_noise=True, noise_seed=12345, device=device,
            )
            model, model_cfg = build_cont_model(model_key)
            cfg = TrainConfig(
                model_name=model_cfg["model_name"],
                seed=42,
                device=str(device),
                history_length=hist_len,
                prediction_horizon=p,
                noisy_history=True,
                history_snr_db=float(snr_db),
                fresh_train_noise=True,
                noise_seed=12345,
                batch_size=256,
                max_epochs=80,
                early_stopping_patience=10,
                learning_rate=1e-3,
                min_lr=1e-5,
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
                config=cfg,
                run_dir=rdir,
                extra_metadata={"dataset_path": str(cont_path), "model_config": model_cfg},
            )
            print(
                f"  -> DONE {rdir.name} in {summary['total_train_seconds']:.1f}s "
                f"| best_ep={summary['best_epoch']} | val={summary['best_val_nmse_db']:.3f} dB",
                flush=True,
            )


def _compute_metrics(h_pred: np.ndarray, h_true: np.ndarray, train_mean_power: float) -> dict[str, float]:
    eps = 1e-12
    pred_c = np.asarray(h_pred, dtype=np.complex128)
    true_c = np.asarray(h_true, dtype=np.complex128)
    nmse_lin = float(np.sum(np.abs(pred_c - true_c) ** 2)) / max(float(np.sum(np.abs(true_c) ** 2)), 1e-15)
    nmse_db = 10.0 * math.log10(max(nmse_lin, 1e-15))

    rho = calibrate_mrt_rho(snr_ref_db=10.0, train_mean_power=train_mean_power)
    gp = np.abs(np.sum(true_c * design_mrt_precoder(pred_c, eps=eps), axis=-1)) ** 2
    go = np.abs(np.sum(true_c * design_mrt_precoder(true_c, eps=eps), axis=-1)) ** 2
    rp = np.log2(1.0 + rho * gp)
    ro = np.log2(1.0 + rho * go)
    if float(np.max(rp - ro)) > 1e-6:
        raise RuntimeError(f"Oracle MRT bound violated by {float(np.max(rp - ro)):.3e}")
    r_p, r_o = float(np.mean(rp)), float(np.mean(ro))
    bf = float(np.mean(np.where(go > eps, gp / np.maximum(go, eps), 1.0)))
    return {
        "nmse_linear": round(nmse_lin, 6),
        "nmse_db": round(nmse_db, 4),
        "mrt_rate_bps_hz": round(r_p, 6),
        "oracle_rate_bps_hz": round(r_o, 6),
        "rate_gap_bps_hz": round(r_o - r_p, 6),
        "normalized_bf_gain": round(bf, 6),
    }


def run_benchmark_latency() -> pd.DataFrame:
    """Re-benchmark Table V with 300 warmup + 2000 interleaved iters and assert E2E >= Pure."""
    rows = profile_model_suite(history_length=8, warmup_iters=300, timed_iters=2000, measure_gpu=True)
    rows.extend(profile_model_suite(history_length=2, warmup_iters=300, timed_iters=2000, measure_gpu=True))
    df = pd.DataFrame(rows)

    for _, r in df.iterrows():
        if not pd.isna(r["gpu_pure_ms_median"]):
            assert r["gpu_e2e_ms_median"] >= r["gpu_pure_ms_median"], (
                f"GPU E2E median < Pure median for {r['method']} (L={r['history_length']}): "
                f"{r['gpu_e2e_ms_median']} < {r['gpu_pure_ms_median']}"
            )
            assert r["gpu_e2e_ms_mean"] >= r["gpu_pure_ms_mean"], (
                f"GPU E2E mean < Pure mean for {r['method']} (L={r['history_length']}): "
                f"{r['gpu_e2e_ms_mean']} < {r['gpu_pure_ms_mean']}"
            )

    df.to_csv("results/week6_complexity.csv", index=False)
    print(df[df["history_length"] == 8].to_string(index=False))
    return df


def eval_and_update_all() -> None:
    """Evaluate continuous-speed bounded FiLM cure, merge CSV, update Table III/V & Figure."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    arrays_c, _ = load_csi_npz(Path("data/cdl_full.npz"))

    gen_csv = Path("results/week6_generalization.csv")
    gen_df = pd.read_csv(gen_csv)
    # Remove any previous remediation rows so re-running is idempotent
    gen_df = gen_df[~gen_df["method"].isin(["param_matched_csi_gru_cont", "motion_gru_film_bounded_cont"])].copy()

    new_rows: list[dict[str, Any]] = []
    for mode, ho_speed, suite_key in (
        ("interp", 2.0, "heldout_interp_2p0"),
        ("extrap", 4.0, "heldout_extrap_4p0"),
    ):
        tag = f"{ho_speed:.1f}".replace(".", "p")
        ho_manifest = load_split_manifest(Path(f"data/cdl_full_heldout_{tag}_s42/splits.json"))
        ho_norm_disc = ChannelNormalizer.load_json(Path(f"data/cdl_full_heldout_{tag}_s42/normalizer.json"))

        # EXACT SAME 1,000 unseen test trajectories as the discrete held-out benchmark!
        test_all_idx = ho_manifest.indices_for("test")
        unseen_idx = test_all_idx[np.isclose(arrays_c["speed"][test_all_idx], ho_speed, atol=1e-4)]
        assert unseen_idx.size == 1000

        cont_norm = ChannelNormalizer.load_json(Path(f"data/cdl_cont_speed_{mode}_normalizer.json"))
        denorm_cont = DifferentiableDenormalizer(cont_norm, half_dim=128).to(device)

        for r_tag, hist_len, snr_db, p in CONT_REGIMES:
            # Use exact same test noise calibration (from the model's training normalizer) and deterministic noise seed
            test_buf = VectorizedTrajectorySplit(
                arrays_c, unseen_idx, cont_norm,
                history_length=hist_len, prediction_horizon=p,
                noisy_history=True, history_snr_db=snr_db,
                deterministic_noise=True, noise_seed=12345, device=device,
            )
            for model_key, method_label in (
                ("pm_csi_gru", "param_matched_csi_gru_cont"),
                ("bounded_film", "motion_gru_film_bounded_cont"),
            ):
                rdir = cont_run_dir(mode, model_key, hist_len, snr_db, p)
                ckpt = torch.load(rdir / "best.pt", map_location="cpu", weights_only=False)
                model, _ = build_cont_model(model_key)
                model.load_state_dict(ckpt["model_state_dict"])
                model = model.to(device).eval()
                n_par = count_trainable_parameters(model)

                hp, ht, _ = predict_split_complex(model, test_buf, denorm_cont, batch_size=256)
                # Calibrate MRT rho with the exact same discrete-test reference P_H for apples-to-apples rate comparison
                m = _compute_metrics(hp, ht, train_mean_power=ho_norm_disc.train_mean_power)
                new_rows.append(
                    {
                        "test_suite": suite_key,
                        "target_domain": f"CDL-C unseen v={ho_speed:.1f} m/s",
                        "regime": r_tag,
                        "history_length": hist_len,
                        "history_snr_db": snr_db,
                        "horizon_ms": p,
                        "method": method_label,
                        "num_parameters": n_par,
                        "num_test_trajectories": int(unseen_idx.size),
                        "train_power_P_H": round(cont_norm.train_mean_power, 6),
                        **m,
                        "nmse_db_std": 0.0,
                    }
                )

    gen_df = pd.concat([gen_df, pd.DataFrame(new_rows)], ignore_index=True)
    gen_df.to_csv(gen_csv, index=False)
    print(f"Updated {gen_csv} with continuous-speed + bounded FiLM remediation rows ({len(gen_df)} total rows).")

    # Print crisp diagnostic-to-cure comparison table
    print("\n=== Diagnostic -> Cure Summary (Unseen Speeds, p = 4 ms) ===")
    sub = gen_df[
        (gen_df["test_suite"].isin(["heldout_interp_2p0", "heldout_extrap_4p0"]))
        & (gen_df["horizon_ms"] == 4)
        & (
            gen_df["method"].isin([
                "param_matched_csi_gru",
                "motion_gru_film",
                "param_matched_csi_gru_cont",
                "motion_gru_film_bounded_cont",
            ])
        )
    ]
    print(sub[["test_suite", "regime", "method", "nmse_db", "mrt_rate_bps_hz", "oracle_rate_bps_hz"]].to_string(index=False))

    # Re-render fig_generalization_heldout_cdla.png with the Bounded FiLM (Cont.) cure bar!
    _plot_updated_generalization_figure(gen_df, Path("results/figures/fig_generalization_heldout_cdla.png"))

    # Update frozen_paper_tables.md cleanly (Tables I, II, IV preserved untouched; Table III adds cure rows; Table V updated with p50/mean/p95)
    _update_frozen_paper_tables(
        gen_df=gen_df,
        comp_df=pd.read_csv("results/week6_complexity.csv"),
        md_path=Path("results/frozen_paper_tables.md"),
    )


def _plot_updated_generalization_figure(gen_df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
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

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    suites = [
        ("heldout_interp_2p0", "(a) Held-Out Speed Interp.\nUnseen $v=2.0$ m/s ($p=4$ ms)"),
        ("heldout_extrap_4p0", "(b) Held-Out Speed Extrap.\nUnseen $v=4.0$ m/s ($p=4$ ms)"),
        ("cross_profile_cdl_a_zeroshot", "(c) Cross-Profile Zero-Shot\nCDL-C $\\rightarrow$ CDL-A ($p=4$ ms)"),
    ]
    regimes = [("L8_snr15", "$L=8$\n(15 dB)"), ("L2_snr5", "$L=2$\n(5 dB)")]

    x_reg = np.arange(len(regimes))

    for ax, (suite_key, title) in zip(axes, suites):
        sub_s = gen_df[(gen_df["test_suite"] == suite_key) & (gen_df["horizon_ms"] == 4)]
        if suite_key == "cross_profile_cdl_a_zeroshot":
            methods = [
                ("last_csi", "Last CSI (B0)", "#D55E00"),
                ("ar_l", "AR($L$) Global", "#56B4E9"),
                ("param_matched_csi_gru", "PM CSI-GRU (Disc.)", "#E69F00"),
                ("motion_gru_film", "Unbounded FiLM (Disc.)", "#CC79A7"),
            ]
        else:
            methods = [
                ("ar_l", "AR($L$) Global", "#56B4E9"),
                ("param_matched_csi_gru", "PM CSI-GRU (Disc.)", "#E69F00"),
                ("motion_gru_film", "Unbounded FiLM (Disc.)", "#CC79A7"),
                ("param_matched_csi_gru_cont", "PM CSI-GRU (Cont.)", "#999999"),
                ("motion_gru_film_bounded_cont", "Bounded FiLM (Cont.)", "#009E73"),
            ]

        n_m = len(methods)
        bar_w = 0.78 / n_m
        for m_idx, (m_key, m_lbl, color) in enumerate(methods):
            vals = []
            for r_tag, _ in regimes:
                L_cur = 8 if r_tag == "L8_snr15" else 2
                lookup = f"ar{L_cur}" if m_key == "ar_l" else m_key
                row = sub_s[(sub_s["regime"] == r_tag) & (sub_s["method"] == lookup)].iloc[0]
                vals.append(float(row["nmse_db"]))
            offset = (m_idx - (n_m - 1) / 2.0) * bar_w
            bars = ax.bar(
                x_reg + offset, vals, bar_w, color=color, edgecolor="#222222", linewidth=0.55, label=m_lbl
            )
            for bar, v in zip(bars, vals):
                va = "top" if v < 0 else "bottom"
                dy = -3 if v < 0 else 3
                ax.annotate(
                    f"{v:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=7.2,
                    color="#111111",
                )
        ax.axhline(0.0, color="#444444", linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(x_reg)
        ax.set_xticklabels([r[1] for r in regimes])
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo - 2.6, max(yhi + 1.8, 1.5))

    axes[0].set_ylabel("Test NMSE (dB) [more negative is better]")

    # Collect unique legend handles across all panels cleanly
    seen: dict[str, Any] = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(
        list(seen.values()),
        list(seen.keys()),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=len(seen),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Updated figure: {out_path}", flush=True)


def _update_frozen_paper_tables(gen_df: pd.DataFrame, comp_df: pd.DataFrame, md_path: Path) -> None:
    """Update ONLY Table III (add remediation sub-table) and Table V (fixed p50/mean/p95 latencies)."""
    orig = md_path.read_text(encoding="utf-8")
    # Preserve Tables I, II, and Table III (discrete + CDL-A) and Table IV verbatim!
    idx_t4 = orig.index("## Table IV.")
    idx_t5 = orig.index("## Table V.")

    prefix_before_t4 = orig[:idx_t4].rstrip()
    table4_block = orig[idx_t4:idx_t5].rstrip()

    # Strip any prior Table III-B block if re-running
    if "### Table III-B." in prefix_before_t4:
        prefix_before_t4 = prefix_before_t4[: prefix_before_t4.index("### Table III-B.")].rstrip()

    cure_lines = [
        "",
        "### Table III-B. Held-Out Speed Remediation: Discrete Unbounded FiLM vs. Continuous-Speed Bounded (`tanh`) FiLM (`p = 4 ms`, `62,704` params)",
        "",
        "| Suite | Regime | PM CSI-GRU (Disc.) | Unbounded FiLM (Disc.) | PM CSI-GRU (Cont.) | **Bounded FiLM (Cont.)** | Cure Gain vs. Unbounded | Bounded FiLM vs. PM (Cont.) | MRT Rate: PM (Cont.) / Bounded FiLM (Oracle) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for suite in ("heldout_interp_2p0", "heldout_extrap_4p0"):
        for r_tag, _, _, p in CONT_REGIMES:
            sub = gen_df[(gen_df["test_suite"] == suite) & (gen_df["regime"] == r_tag) & (gen_df["horizon_ms"] == p)]
            pm_d = float(sub[sub["method"] == "param_matched_csi_gru"]["nmse_db"].iloc[0])
            ub_d = float(sub[sub["method"] == "motion_gru_film"]["nmse_db"].iloc[0])
            pm_c = sub[sub["method"] == "param_matched_csi_gru_cont"].iloc[0]
            bf_c = sub[sub["method"] == "motion_gru_film_bounded_cont"].iloc[0]
            orac = float(sub[sub["method"] == "oracle_csi"]["mrt_rate_bps_hz"].iloc[0])
            cure_gain = ub_d - float(bf_c["nmse_db"])
            vs_pm_c = float(pm_c["nmse_db"]) - float(bf_c["nmse_db"])
            s1 = "+" if cure_gain >= 0 else ""
            s2 = "+" if vs_pm_c >= 0 else ""
            cure_lines.append(
                f"| `{suite}` | `{r_tag}` | {pm_d:.2f} | {ub_d:.2f} | {float(pm_c['nmse_db']):.2f} | "
                f"**{float(bf_c['nmse_db']):.2f}** | `{s1}{cure_gain:.2f} dB` | `{s2}{vs_pm_c:.2f} dB` | "
                f"{float(pm_c['mrt_rate_bps_hz']):.4f} / {float(bf_c['mrt_rate_bps_hz']):.4f} ({orac:.4f}) |"
            )

    t5_lines = [
        "## Table V. Model Complexity & Single-Sample (`batch = 1`) Inference Latency (`L = 8`, 300 warm-up + 2,000 interleaved iters)",
        "",
        "| Method | Params | MACs | FLOPs | CPU Pure (ms, p50 / mean / p95) | GPU Pure (ms, p50 / mean / p95) | GPU E2E w/ H2D+D2H (ms, p50 / mean / p95) | GPU Peak VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df[comp_df["history_length"] == 8].iterrows():
        gpu_p = (
            "N/A"
            if pd.isna(r["gpu_pure_ms_median"])
            else f"{r['gpu_pure_ms_median']:.3f} / {r['gpu_pure_ms_mean']:.3f} / {r['gpu_pure_ms_p95']:.3f}"
        )
        gpu_e = (
            "N/A"
            if pd.isna(r["gpu_e2e_ms_median"])
            else f"{r['gpu_e2e_ms_median']:.3f} / {r['gpu_e2e_ms_mean']:.3f} / {r['gpu_e2e_ms_p95']:.3f}"
        )
        t5_lines.append(
            f"| `{r['method']}` | {int(r['num_parameters']):,} | {int(r['macs']):,} | {int(r['flops']):,} | "
            f"{r['cpu_pure_ms_median']:.3f} / {r['cpu_pure_ms_mean']:.3f} / {r['cpu_pure_ms_p95']:.3f} | "
            f"{gpu_p} | {gpu_e} | {r['gpu_peak_vram_mib']:.2f} |"
        )

    new_md = (
        prefix_before_t4
        + "\n"
        + "\n".join(cure_lines)
        + "\n\n"
        + table4_block
        + "\n\n"
        + "\n".join(t5_lines)
        + "\n"
    )
    md_path.write_text(new_md, encoding="utf-8")
    print(f"Updated {md_path} (Tables I, II, IV preserved verbatim; Table III-B and Table V updated).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-Week-7 latency fix and bounded FiLM remediation.")
    parser.add_argument(
        "--stage",
        choices=("benchmark_latency", "generate_cont_data", "train_cont", "eval_and_update"),
        required=True,
    )
    parser.add_argument("--mode", choices=("interp", "extrap"), default="interp")
    args = parser.parse_args()

    if args.stage == "benchmark_latency":
        run_benchmark_latency()
    elif args.stage == "generate_cont_data":
        generate_continuous_speed_dataset(
            "interp", num_trajectories=2550, seed=3042, out_path=Path("data/cdl_cont_speed_interp.npz")
        )
        generate_continuous_speed_dataset(
            "extrap", num_trajectories=2550, seed=3043, out_path=Path("data/cdl_cont_speed_extrap.npz")
        )
    elif args.stage == "train_cont":
        train_continuous_models(args.mode)
    elif args.stage == "eval_and_update":
        eval_and_update_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
