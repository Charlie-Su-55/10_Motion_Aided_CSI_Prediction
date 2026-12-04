"""NMSE, MRT beamforming rate, and inference complexity evaluation."""

from motion_csi.evaluation.beamforming import (
    calibrate_mrt_rho,
    design_mrt_precoder,
    evaluate_mrt_beamforming,
)
from motion_csi.evaluation.complexity import (
    benchmark_ar_cpu_latency,
    benchmark_torch_model_latency,
    estimate_ar_complexity,
    estimate_gru_model_complexity,
    profile_model_suite,
)
from motion_csi.evaluation.nmse import (
    compute_nmse,
    compute_sample_mean_nmse,
    evaluate_nmse_by_speed,
)

__all__ = [
    "benchmark_ar_cpu_latency",
    "benchmark_torch_model_latency",
    "calibrate_mrt_rho",
    "compute_nmse",
    "compute_sample_mean_nmse",
    "design_mrt_precoder",
    "estimate_ar_complexity",
    "estimate_gru_model_complexity",
    "evaluate_mrt_beamforming",
    "evaluate_nmse_by_speed",
    "profile_model_suite",
]
