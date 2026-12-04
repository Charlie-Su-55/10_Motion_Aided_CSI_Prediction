"""Model complexity (parameters, theoretical MACs/FLOPs) and CPU/GPU latency profiling.

Provides exact single-sample (batch=1) analytical MAC/FLOP counts and measured
edge inference latency with warm-up + repeated timing, explicitly separating
pure on-device model forward pass from host-to-device (H2D) and device-to-host
(D2H) transfer overhead.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from motion_csi.models.gru import CSIOnlyGRU, count_trainable_parameters
from motion_csi.models.motion_residual_gru import MotionResidualGRU


def estimate_ar_complexity(
    order: int = 8,
    num_subcarriers: int = 16,
    num_antennas: int = 8,
) -> dict[str, int]:
    """Analytical parameters and real MACs/FLOPs for complex scalar AR(K) FIR.

    Each complex multiply ``a_k * h_{t-k}`` uses 4 real multiplications and 2
    real additions (4 real MACs = 8 real FLOPs) across ``F * Nt`` complex taps.
    """
    n_complex = num_subcarriers * num_antennas
    real_params = 2 * int(order)  # K complex scalar coefficients
    macs = 4 * int(order) * n_complex
    return {
        "num_parameters": real_params,
        "macs": int(macs),
        "flops": int(2 * macs),
    }


def estimate_gru_model_complexity(
    model: nn.Module,
    history_length: int = 8,
) -> dict[str, int]:
    """Exact layer-by-layer theoretical MACs and FLOPs for ``batch = 1``.

    Counts:
        - ``Linear(in, out)``: ``in * out`` MACs per time step (or once for MLP/head).
        - ``GRU(in, H, num_layers)``: ``L * 3 * (in * H + H * H)`` MACs for layer 0,
          plus ``L * 3 * (H * H + H * H)`` for subsequent layers.
        - FiLM elementwise modulation: ``L * proj_dim + hidden_size`` MACs.
    """
    L = int(history_length)
    n_params = count_trainable_parameters(model)

    if isinstance(model, CSIOnlyGRU):
        D = model.input_dim
        P = model.proj_dim
        H = model.hidden_size
        macs = 0
        macs += L * D * P  # in_proj over L steps
        macs += L * 3 * (P * H + H * H)  # GRU layer 0
        if model.num_layers > 1:
            macs += (model.num_layers - 1) * L * 3 * (2 * H * H)
        macs += H * D  # out_head
        return {"num_parameters": n_params, "macs": int(macs), "flops": int(2 * macs)}

    if isinstance(model, MotionResidualGRU):
        D = model.input_dim
        P = model.proj_dim
        H = model.hidden_size
        M = model.motion_embed_dim
        macs = 0
        macs += 1 * M + M * M  # motion_mlp: Linear(1, M) + Linear(M, M)
        macs += L * D * P  # in_proj over L steps
        if model.fusion == "film":
            macs += M * (2 * P) + L * P  # film_in linear + L*P scale mults
            macs += L * 3 * (P * H + H * H)  # GRU layer 0
            if model.num_layers > 1:
                macs += (model.num_layers - 1) * L * 3 * (2 * H * H)
            macs += M * (2 * H) + H  # film_out linear + H scale mults
            macs += H * D  # out_head
        else:
            macs += L * 3 * (P * H + H * H)
            if model.num_layers > 1:
                macs += (model.num_layers - 1) * L * 3 * (2 * H * H)
            macs += (H + M) * D  # concat out_head
        return {"num_parameters": n_params, "macs": int(macs), "flops": int(2 * macs)}

    raise TypeError(f"Unsupported model type for analytical MAC estimation: {type(model).__name__}")


def benchmark_ar_cpu_latency(
    order: int = 8,
    num_subcarriers: int = 16,
    num_antennas: int = 8,
    warmup_iters: int = 50,
    timed_iters: int = 500,
) -> dict[str, float]:
    """Measure single-sample NumPy CPU latency for complex AR(K) prediction."""
    rng = np.random.default_rng(42)
    h_hist = (
        rng.normal(size=(1, order, num_subcarriers, num_antennas))
        + 1j * rng.normal(size=(1, order, num_subcarriers, num_antennas))
    ).astype(np.complex64)
    coeffs = (rng.normal(size=(order,)) + 1j * rng.normal(size=(order,))).astype(np.complex64)
    coeffs_rev = coeffs[::-1].reshape(1, order, 1, 1)

    for _ in range(warmup_iters):
        _ = np.sum(h_hist * coeffs_rev, axis=1)

    times_ms = np.empty(timed_iters, dtype=np.float64)
    for i in range(timed_iters):
        t0 = time.perf_counter()
        _ = np.sum(h_hist * coeffs_rev, axis=1)
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "cpu_pure_ms_mean": round(float(np.mean(times_ms)), 5),
        "cpu_pure_ms_p95": round(float(np.percentile(times_ms, 95)), 5),
        "gpu_pure_ms_mean": float("nan"),
        "gpu_pure_ms_p95": float("nan"),
        "gpu_e2e_ms_mean": float("nan"),
        "gpu_e2e_ms_p95": float("nan"),
        "gpu_peak_vram_mib": 0.0,
    }


@torch.inference_mode()
def benchmark_torch_model_latency(
    model: nn.Module,
    *,
    history_length: int = 8,
    input_dim: int = 256,
    warmup_iters: int = 50,
    timed_iters: int = 500,
    measure_gpu: bool = True,
) -> dict[str, float]:
    """Measure batch=1 CPU pure, GPU pure, and GPU end-to-end (H2D+fwd+D2H) latency."""
    # --- CPU Pure ---
    model_cpu = model.to("cpu").eval()
    x_cpu = torch.randn(1, history_length, input_dim, dtype=torch.float32)
    s_cpu = torch.tensor([0.5], dtype=torch.float32)

    for _ in range(warmup_iters):
        _ = model_cpu(x_cpu, s_cpu)

    cpu_times = np.empty(timed_iters, dtype=np.float64)
    for i in range(timed_iters):
        t0 = time.perf_counter()
        _ = model_cpu(x_cpu, s_cpu)
        cpu_times[i] = (time.perf_counter() - t0) * 1000.0

    result: dict[str, float] = {
        "cpu_pure_ms_mean": round(float(np.mean(cpu_times)), 5),
        "cpu_pure_ms_p95": round(float(np.percentile(cpu_times, 95)), 5),
        "gpu_pure_ms_mean": float("nan"),
        "gpu_pure_ms_p95": float("nan"),
        "gpu_e2e_ms_mean": float("nan"),
        "gpu_e2e_ms_p95": float("nan"),
        "gpu_peak_vram_mib": 0.0,
    }

    if measure_gpu and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model_gpu = model.to(device).eval()
        x_gpu = x_cpu.to(device)
        s_gpu = s_cpu.to(device)

        # Warm-up pure GPU forward
        for _ in range(warmup_iters):
            _ = model_gpu(x_gpu, s_gpu)
        torch.cuda.synchronize(device)

        # Pure on-device GPU forward latency
        gpu_pure_times = np.empty(timed_iters, dtype=np.float64)
        for i in range(timed_iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model_gpu(x_gpu, s_gpu)
            torch.cuda.synchronize(device)
            gpu_pure_times[i] = (time.perf_counter() - t0) * 1000.0

        # End-to-end GPU latency including H2D copy + forward + D2H copy
        for _ in range(warmup_iters):
            _ = model_gpu(x_cpu.to(device), s_cpu.to(device)).cpu()
        torch.cuda.synchronize(device)

        gpu_e2e_times = np.empty(timed_iters, dtype=np.float64)
        for i in range(timed_iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out_host = model_gpu(x_cpu.to(device), s_cpu.to(device)).cpu()
            torch.cuda.synchronize(device)
            _ = out_host
            gpu_e2e_times[i] = (time.perf_counter() - t0) * 1000.0

        peak_vram_mib = float(torch.cuda.max_memory_allocated(device)) / (1024**2)
        result.update(
            {
                "gpu_pure_ms_mean": round(float(np.mean(gpu_pure_times)), 5),
                "gpu_pure_ms_p95": round(float(np.percentile(gpu_pure_times, 95)), 5),
                "gpu_e2e_ms_mean": round(float(np.mean(gpu_e2e_times)), 5),
                "gpu_e2e_ms_p95": round(float(np.percentile(gpu_e2e_times, 95)), 5),
                "gpu_peak_vram_mib": round(peak_vram_mib, 3),
            }
        )
        # Restore CPU to avoid holding GPU memory unnecessarily
        model.to("cpu")

    return result


def profile_model_suite(
    history_length: int = 8,
    warmup_iters: int = 50,
    timed_iters: int = 500,
    measure_gpu: bool = True,
) -> list[dict[str, Any]]:
    """Profile AR(8), param_matched_csi_gru, motion_gru_concat, and motion_gru_film."""
    from motion_csi.models.motion_residual_gru import build_param_matched_csi_gru

    rows: list[dict[str, Any]] = []

    ar_comp = estimate_ar_complexity(order=history_length)
    ar_lat = benchmark_ar_cpu_latency(
        order=history_length, warmup_iters=warmup_iters, timed_iters=timed_iters
    )
    rows.append(
        {
            "method": f"ar{history_length}",
            "history_length": int(history_length),
            **ar_comp,
            **ar_lat,
        }
    )

    torch_models: list[tuple[str, nn.Module]] = [
        ("param_matched_csi_gru", build_param_matched_csi_gru(residual=False)),
        ("motion_gru_concat", MotionResidualGRU(fusion="concat", residual=False)),
        ("motion_gru_film", MotionResidualGRU(fusion="film", residual=False)),
    ]
    for name, mod in torch_models:
        comp = estimate_gru_model_complexity(mod, history_length=history_length)
        lat = benchmark_torch_model_latency(
            mod,
            history_length=history_length,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            measure_gpu=measure_gpu,
        )
        rows.append(
            {
                "method": name,
                "history_length": int(history_length),
                **comp,
                **lat,
            }
        )
    return rows
