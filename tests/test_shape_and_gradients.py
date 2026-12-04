"""Tests for CSI-only GRU shapes, parameter budget, gradients, and training loss."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.models.gru import CSIOnlyGRU, count_trainable_parameters
from motion_csi.models.linear_ar import ComplexARPredictor
from motion_csi.models.motion_residual_gru import (
    MotionResidualGRU,
    build_param_matched_csi_gru,
)
from motion_csi.training.losses import DifferentiableDenormalizer, SampleNMSELoss
from motion_csi.training.trainer import perturb_speeds_relative


def _make_dummy_normalizer() -> ChannelNormalizer:
    return ChannelNormalizer(
        mean_real=0.02,
        std_real=1.32,
        mean_imag=-0.01,
        std_imag=1.31,
        train_mean_power=3.49,
        speed_mean=1.875,
        speed_std=1.34,
        num_train_trajectories=100,
    )


@pytest.mark.parametrize("residual", [True, False])
def test_csi_gru_shapes_parameter_count_and_gradients(residual: bool) -> None:
    torch.manual_seed(42)
    model = CSIOnlyGRU(input_dim=256, proj_dim=64, hidden_size=64, num_layers=1, residual=residual)
    n_params = count_trainable_parameters(model)
    # 256*64+64 + 3*(64*64+64*64+128) + 64*256+256 = 58,048
    assert n_params == 58_048, f"Unexpected parameter count: {n_params}"

    x = torch.randn(16, 8, 256)
    target = torch.randn(16, 256)
    out = model(x)
    assert out.shape == (16, 256)
    assert torch.isfinite(out).all()

    loss_fn = SampleNMSELoss(eps=1e-8)
    loss = loss_fn(out, target)
    assert loss.ndim == 0 and torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient on {name}"


def test_differentiable_denormalizer_and_one_step_descent() -> None:
    torch.manual_seed(7)
    norm = _make_dummy_normalizer()
    denorm = DifferentiableDenormalizer(norm, half_dim=128)

    # Check exact agreement with ChannelNormalizer.flat_real_to_complex
    h_raw = (np.random.default_rng(0).normal(size=(4, 16, 8)) + 1j * np.random.default_rng(1).normal(size=(4, 16, 8))).astype(
        np.complex64
    )
    x_norm = torch.from_numpy(norm.complex_to_flat_real(h_raw, normalize=True))
    x_phys_torch = denorm(x_norm).numpy()
    x_phys_np = norm.complex_to_flat_real(h_raw, normalize=False)
    np.testing.assert_allclose(x_phys_torch, x_phys_np, atol=1e-5, rtol=1e-5)

    # Verify a few AdamW steps reduce SampleNMSELoss on a fixed synthetic batch
    model = CSIOnlyGRU(input_dim=256, proj_dim=64, hidden_size=64, residual=True)
    loss_fn = SampleNMSELoss(eps=1e-8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    hist = torch.randn(32, 8, 256)
    # Smooth target close to last frame
    target_phys = denorm(hist[:, -1, :] + 0.05 * torch.randn(32, 256)).detach()

    loss_init = float(loss_fn(denorm(model(hist)), target_phys).item())
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(denorm(model(hist)), target_phys)
        loss.backward()
        opt.step()
    loss_final = float(loss_fn(denorm(model(hist)), target_phys).item())
    assert loss_final < loss_init * 0.5, f"Expected substantial loss reduction: {loss_init:.4f} -> {loss_final:.4f}"


def test_chunked_ar8_matches_exact_normal_equations() -> None:
    rng = np.random.default_rng(42)
    h_hist = (rng.normal(size=(30, 8, 4, 2)) + 1j * rng.normal(size=(30, 8, 4, 2))).astype(np.complex64)
    true_a = np.array([0.7, 0.2, 0.05, 0.02, 0.01, -0.01, 0.005, 0.002], dtype=np.complex128)
    h_tgt = sum(true_a[k] * h_hist[:, -1 - k] for k in range(8)).astype(np.complex64)

    ar8 = ComplexARPredictor(order=8, ridge_lambda=1e-8).fit(h_hist, h_tgt)
    assert ar8.coeffs_global is not None
    np.testing.assert_allclose(ar8.coeffs_global, true_a, atol=1e-4)
    pred = ar8.predict(h_hist)
    np.testing.assert_allclose(pred, h_tgt, atol=1e-4)


@pytest.mark.parametrize("fusion", ["concat", "film"])
@pytest.mark.parametrize("residual", [False, True])
def test_motion_gru_shapes_param_matching_and_gradients(fusion: str, residual: bool) -> None:
    torch.manual_seed(42)
    motion_model = MotionResidualGRU(
        input_dim=256,
        proj_dim=64,
        hidden_size=64,
        num_layers=1,
        motion_embed_dim=16,
        fusion=fusion,  # type: ignore[arg-type]
        residual=residual,
    )
    matched_csi = build_param_matched_csi_gru(residual=residual)

    n_motion = count_trainable_parameters(motion_model)
    n_matched = count_trainable_parameters(matched_csi)
    rel_diff = abs(n_motion - n_matched) / max(n_motion, 1)
    assert rel_diff <= 0.05, f"Parameter gap exceeds 5%: motion={n_motion}, matched={n_matched} ({rel_diff:.2%})"

    x = torch.randn(16, 8, 256)
    speed = torch.randn(16)
    target = torch.randn(16, 256)

    # For FiLM, run one optimizer step first so zero-initialized film layers receive gradients and become speed-sensitive
    opt = torch.optim.AdamW(motion_model.parameters(), lr=1e-2)
    loss_fn = SampleNMSELoss(eps=1e-8)

    out1 = motion_model(x, speed)
    assert out1.shape == (16, 256) and torch.isfinite(out1).all()
    loss1 = loss_fn(out1, target)
    loss1.backward()

    # Check gradients flow into core GRU + out_head + FiLM/concat path
    for name, p in motion_model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
    opt.step()
    opt.zero_grad(set_to_none=True)

    # After 1 update step, ALL parameters (including motion_mlp) must have non-zero grad and output must depend on speed
    out2 = motion_model(x, speed)
    out2_diff_speed = motion_model(x, speed + 2.5)
    assert float((out2 - out2_diff_speed).abs().max().item()) > 1e-6, (
        f"Expected MotionResidualGRU({fusion}) output to respond to scalar speed."
    )
    loss_fn(out2, target).backward()
    for name, p in motion_model.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {name}"


def test_relative_speed_perturbation_bounds_and_determinism() -> None:
    speeds = np.array([0.5, 1.0, 2.0, 4.0] * 100, dtype=np.float32)

    u1 = perturb_speeds_relative(speeds, mode="uniform", rel_level=0.20, seed=42)
    u2 = perturb_speeds_relative(speeds, mode="uniform", rel_level=0.20, seed=42)
    np.testing.assert_array_equal(u1, u2)
    assert np.all(u1 >= 0.0)
    rel_err = np.abs(u1 - speeds) / speeds
    assert float(np.max(rel_err)) <= 0.20 + 1e-6

    g = perturb_speeds_relative(speeds, mode="gaussian", rel_level=0.30, seed=7)
    assert np.all(g >= 0.0)
    assert not np.allclose(g, speeds)


def test_bounded_film_parameter_count_and_extrapolation_stability() -> None:
    torch.manual_seed(42)
    unbounded = MotionResidualGRU(fusion="film", residual=False, bounded_film=False)
    bounded = MotionResidualGRU(fusion="film", residual=False, bounded_film=True)

    # Zero extra trainable parameters
    assert count_trainable_parameters(bounded) == count_trainable_parameters(unbounded) == 62_704

    # Give film layers non-zero weights so modulation is active
    with torch.no_grad():
        for layer in (bounded.film_in, bounded.film_out):
            assert layer is not None
            layer.weight.fill_(0.5)
            layer.bias.zero_()

    x = torch.randn(8, 8, 256)
    extreme_speed = torch.full((8,), 10.0)
    out = bounded(x, extreme_speed)
    assert out.shape == (8, 256)
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) < 50.0

    # Verify gradients flow cleanly through tanh-bounded FiLM
    loss = out.pow(2).mean()
    loss.backward()
    for name, p in bounded.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
