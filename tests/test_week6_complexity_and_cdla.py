"""Week 6 tests: complexity profiling, CDL-A zero-shot artifact, and held-out split zero-leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.splits import load_split_manifest, verify_no_split_overlap
from motion_csi.evaluation.complexity import (
    benchmark_ar_cpu_latency,
    benchmark_torch_model_latency,
    estimate_ar_complexity,
    estimate_gru_model_complexity,
)
from motion_csi.models.motion_residual_gru import (
    MotionResidualGRU,
    build_param_matched_csi_gru,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_analytical_complexity_and_latency_profiler() -> None:
    ar8_c = estimate_ar_complexity(order=8)
    assert ar8_c == {"num_parameters": 16, "macs": 4096, "flops": 8192}

    pm_gru = build_param_matched_csi_gru(residual=False)
    film_gru = MotionResidualGRU(fusion="film", residual=False)
    concat_gru = MotionResidualGRU(fusion="concat", residual=False)

    c_pm = estimate_gru_model_complexity(pm_gru, history_length=8)
    c_film = estimate_gru_model_complexity(film_gru, history_length=8)
    c_concat = estimate_gru_model_complexity(concat_gru, history_length=8)

    assert c_pm["num_parameters"] == 62_421
    assert c_concat["num_parameters"] == 62_448
    assert c_film["num_parameters"] == 62_704
    assert c_film["flops"] == 2 * c_film["macs"]
    # FiLM uses proj=64/hidden=64 vs PM 68/67, so FiLM actually has fewer MACs
    assert c_film["macs"] < c_pm["macs"]

    ar_lat = benchmark_ar_cpu_latency(order=8, warmup_iters=5, timed_iters=20)
    assert ar_lat["cpu_pure_ms_median"] > 0.0
    assert ar_lat["cpu_pure_ms_mean"] > 0.0
    assert ar_lat["cpu_pure_ms_p95"] >= ar_lat["cpu_pure_ms_median"]

    film_lat = benchmark_torch_model_latency(
        film_gru, history_length=8, warmup_iters=10, timed_iters=40, measure_gpu=True
    )
    assert film_lat["cpu_pure_ms_median"] > 0.0
    assert film_lat["gpu_pure_ms_median"] > 0.0
    assert film_lat["gpu_e2e_ms_median"] > 0.0
    assert film_lat["gpu_e2e_ms_p95"] >= film_lat["gpu_e2e_ms_median"]
    assert film_lat["gpu_peak_vram_mib"] > 0.0


def test_cdl_a_independent_dataset_contract() -> None:
    cdl_a_path = REPO_ROOT / "data" / "cdl_a_test.npz"
    assert cdl_a_path.is_file(), f"Missing CDL-A zero-shot test dataset: {cdl_a_path}"
    arrays, meta = load_csi_npz(cdl_a_path)

    assert arrays["H"].shape == (600, 64, 16, 8)
    assert arrays["H"].dtype == np.complex64
    assert np.all(arrays["scenario_id"] == 0)  # CDL-A == 0
    assert np.isfinite(arrays["H"].real).all() and np.isfinite(arrays["H"].imag).all()
    assert meta.get("seed") == 2027

    unique_speeds, counts = np.unique(arrays["speed"], return_counts=True)
    np.testing.assert_allclose(unique_speeds, np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32))
    assert list(counts) == [150, 150, 150, 150]


def test_heldout_speed_splits_strict_zero_leakage() -> None:
    cdl_c_path = REPO_ROOT / "data" / "cdl_full.npz"
    assert cdl_c_path.is_file()
    arrays, _ = load_csi_npz(cdl_c_path)
    speeds = arrays["speed"]

    for ho_speed, folder in ((2.0, "cdl_full_heldout_2p0_s42"), (4.0, "cdl_full_heldout_4p0_s42")):
        sdir = REPO_ROOT / "data" / folder
        assert (sdir / "splits.json").is_file() and (sdir / "normalizer.json").is_file()
        manifest = load_split_manifest(sdir / "splits.json")
        verify_no_split_overlap(manifest, expected_total=4000)

        assert not np.any(np.isclose(speeds[manifest.indices_for("train")], ho_speed, atol=1e-4))
        assert not np.any(np.isclose(speeds[manifest.indices_for("val")], ho_speed, atol=1e-4))
        unseen_in_test = int(np.sum(np.isclose(speeds[manifest.indices_for("test")], ho_speed, atol=1e-4)))
        assert unseen_in_test == 1000


def test_week6_frozen_artifacts_present_and_valid() -> None:
    for rel in (
        "results/week6_multiseed.csv",
        "results/week6_generalization.csv",
        "results/week6_complexity.csv",
        "results/frozen_paper_tables.md",
        "results/figures/fig_window_ablation.png",
        "results/figures/fig_generalization_heldout_cdla.png",
    ):
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty Week 6 artifact: {p}"

    ms_df = pd.read_csv(REPO_ROOT / "results" / "week6_multiseed.csv")
    sum_df = ms_df[ms_df["row_type"] == "summary_3seed"]
    # 10 regimes x 2 models = 20 summary rows, all with finite mean and std
    assert len(sum_df) == 20
    assert sum_df["nmse_db"].notna().all()
    assert sum_df["nmse_db_std"].notna().all()

    # Physical consistency check on frozen complexity benchmark (GPU E2E >= GPU Pure)
    comp_df = pd.read_csv(REPO_ROOT / "results" / "week6_complexity.csv")
    gpu_rows = comp_df[comp_df["gpu_pure_ms_median"].notna()]
    assert len(gpu_rows) >= 6
    assert (gpu_rows["gpu_e2e_ms_median"] >= gpu_rows["gpu_pure_ms_median"]).all(), (
        "GPU E2E median latency must be >= GPU Pure median latency"
    )
    assert (gpu_rows["gpu_e2e_ms_mean"] >= gpu_rows["gpu_pure_ms_mean"]).all(), (
        "GPU E2E mean latency must be >= GPU Pure mean latency"
    )

    # Bounded FiLM + continuous-speed remediation rows present in generalization CSV
    gen_df = pd.read_csv(REPO_ROOT / "results" / "week6_generalization.csv")
    cont_film = gen_df[gen_df["method"] == "motion_gru_film_bounded_cont"]
    assert len(cont_film) == 4
    assert cont_film["nmse_db"].notna().all()
