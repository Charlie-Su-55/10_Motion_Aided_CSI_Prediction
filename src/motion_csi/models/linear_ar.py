"""B1 baselines: Linear extrapolation and training-fitted complex AR(p) predictors."""

from __future__ import annotations

import numpy as np


class LinearExtrapolationPredictor:
    """Parameter-free first-order linear extrapolation: ``H[t] + p * (H[t] - H[t-1])``."""

    name: str = "linear_extrap"

    def predict(self, h_hist: np.ndarray, horizon: int = 1) -> np.ndarray:
        """Extrapolate linearly from the last two observed history frames."""
        arr = np.asarray(h_hist, dtype=np.complex64)
        if arr.ndim < 3 or arr.shape[-3] < 2:
            raise ValueError(
                f"Linear extrapolation requires L >= 2 frames in [..., L, F, Nt], got {arr.shape}"
            )
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        h_last = arr[..., -1, :, :]
        h_prev = arr[..., -2, :, :]
        return (h_last + float(horizon) * (h_last - h_prev)).astype(np.complex64)


class ComplexARPredictor:
    """Direct-horizon complex AR(K) linear predictor fitted strictly on training data.

    Predicts future CSI at horizon ``p`` as a complex linear combination of the
    ``order`` most recent observed frames:

        H_hat[t + p] = sum_{k=0}^{order-1} a_k * H_obs[t - k]

    Coefficients ``a in C^{order}`` are solved via ridge-regularized complex
    normal equations ``(X^H X + lambda * I) a = X^H y`` over all training
    windows, subcarriers, and BS antennas (or per speed stratum when
    ``speed_conditioned=True``).
    """

    def __init__(
        self,
        order: int = 2,
        ridge_lambda: float = 1e-4,
        speed_conditioned: bool = False,
    ) -> None:
        if order < 1:
            raise ValueError(f"AR order must be >= 1, got {order}")
        if ridge_lambda < 0.0:
            raise ValueError(f"ridge_lambda must be >= 0, got {ridge_lambda}")
        self.order = int(order)
        self.ridge_lambda = float(ridge_lambda)
        self.speed_conditioned = bool(speed_conditioned)
        self.name = (
            f"ar{self.order}_speed" if self.speed_conditioned else f"ar{self.order}"
        )
        self.coeffs_global: np.ndarray | None = None
        self.coeffs_by_speed: dict[float, np.ndarray] = {}

    @staticmethod
    def _solve_ridge(h_hist: np.ndarray, h_target: np.ndarray, order: int, ridge_lambda: float) -> np.ndarray:
        """Fit ``order`` complex scalar AR coefficients via normal equations."""
        hist = np.asarray(h_hist, dtype=np.complex128)
        tgt = np.asarray(h_target, dtype=np.complex128)
        if hist.ndim != 4 or tgt.ndim != 3:
            raise ValueError(
                f"Expected h_hist [N, L, F, Nt] and h_target [N, F, Nt], got {hist.shape} and {tgt.shape}"
            )
        if hist.shape[1] < order:
            raise ValueError(f"History length L={hist.shape[1]} < AR order={order}")

        # Build lag columns [h(t), h(t-1), ..., h(t-order+1)] flattened over (N, F, Nt)
        # Shape: [N * F * Nt, order]
        lags = [hist[:, -1 - k, :, :].reshape(-1) for k in range(order)]
        X = np.stack(lags, axis=1)
        y = tgt.reshape(-1)

        gram = X.conj().T @ X
        rhs = X.conj().T @ y
        # Scale ridge relative to average diagonal power for scale-invariant conditioning
        diag_scale = float(np.real(np.trace(gram)) / max(order, 1))
        reg = ridge_lambda * max(diag_scale, 1e-12) * np.eye(order, dtype=np.complex128)
        coeffs = np.linalg.solve(gram + reg, rhs)
        return coeffs.astype(np.complex128)

    def fit(
        self,
        h_hist_train: np.ndarray,
        h_target_train: np.ndarray,
        speeds_train: np.ndarray | None = None,
    ) -> ComplexARPredictor:
        """Fit AR(K) coefficients strictly on the training split."""
        self.coeffs_global = self._solve_ridge(
            h_hist_train, h_target_train, self.order, self.ridge_lambda
        )
        self.coeffs_by_speed = {}
        if self.speed_conditioned:
            if speeds_train is None:
                raise ValueError("speeds_train is required when speed_conditioned=True.")
            spd = np.round(np.asarray(speeds_train, dtype=np.float64), 4)
            for v in sorted(float(x) for x in np.unique(spd)):
                mask = np.isclose(spd, v, atol=1e-4)
                self.coeffs_by_speed[v] = self._solve_ridge(
                    h_hist_train[mask],
                    h_target_train[mask],
                    self.order,
                    self.ridge_lambda,
                )
        return self

    def _apply_coeffs(self, h_hist: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        hist = np.asarray(h_hist, dtype=np.complex128)
        out = np.zeros(
            (hist.shape[0], hist.shape[2], hist.shape[3]), dtype=np.complex128
        )
        for k in range(self.order):
            out += coeffs[k] * hist[:, -1 - k, :, :]
        return out.astype(np.complex64)

    def predict(
        self,
        h_hist: np.ndarray,
        speeds: np.ndarray | None = None,
        horizon: int = 1,
    ) -> np.ndarray:
        """Predict future CSI ``[N, F, Nt]`` using fitted AR(K) coefficients."""
        _ = horizon
        if self.coeffs_global is None:
            raise RuntimeError("ComplexARPredictor must be fitted before calling predict().")

        if not self.speed_conditioned:
            return self._apply_coeffs(h_hist, self.coeffs_global)

        if speeds is None:
            raise ValueError("speeds must be provided when speed_conditioned=True.")
        spd = np.round(np.asarray(speeds, dtype=np.float64), 4)
        out = np.empty((h_hist.shape[0], h_hist.shape[2], h_hist.shape[3]), dtype=np.complex64)
        known_speeds = np.array(sorted(self.coeffs_by_speed.keys()), dtype=np.float64)

        for v in np.unique(spd):
            mask = np.isclose(spd, v, atol=1e-4)
            nearest = float(known_speeds[np.argmin(np.abs(known_speeds - v))])
            out[mask] = self._apply_coeffs(h_hist[mask], self.coeffs_by_speed[nearest])
        return out
