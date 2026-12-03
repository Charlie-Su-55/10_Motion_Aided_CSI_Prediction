"""Tests for CSI-only GRU shapes, parameter budget, gradients, and training loss."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.models.gru import CSIOnlyGRU, count_trainable_parameters
from motion_csi.models.linear_ar import ComplexARPredictor
from motion_csi.training.losses import DifferentiableDenormalizer, SampleNMSELoss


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
