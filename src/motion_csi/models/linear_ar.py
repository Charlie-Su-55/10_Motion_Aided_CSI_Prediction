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
    def _solve_ridge(
        h_hist: np.ndarray,
        h_target: np.ndarray,
        order: int,
        ridge_lambda: float,
        chunk_size: int = 4096,
    ) -> np.ndarray:
        """Fit ``order`` complex scalar AR coefficients via chunked normal equations.

        Accumulates ``X^H X`` and ``X^H y`` in mini-chunks so fitting ``AR(8)``
        on full-scale datasets (e.g. 2800 trajectories x 56 windows = 156k
        windows) stays below ~100 MiB peak RAM while remaining exact in float64.
        """
        if h_hist.ndim != 4 or h_target.ndim != 3:
            raise ValueError(
                f"Expected h_hist [N, L, F, Nt] and h_target [N, F, Nt], got {h_hist.shape} and {h_target.shape}"
            )
        if h_hist.shape[1] < order:
            raise ValueError(f"History length L={h_hist.shape[1]} < AR order={order}")

        N = h_hist.shape[0]
        gram = np.zeros((order, order), dtype=np.complex128)
        rhs = np.zeros((order,), dtype=np.complex128)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            hist_c = np.asarray(h_hist[start:end], dtype=np.complex128)
            tgt_c = np.asarray(h_target[start:end], dtype=np.complex128)
            lags = [hist_c[:, -1 - k, :, :].reshape(-1) for k in range(order)]
            X = np.stack(lags, axis=1)
            y = tgt_c.reshape(-1)
            gram += X.conj().T @ X
            rhs += X.conj().T @ y

        # Scale ridge relative to average diagonal power for scale-invariant conditioning
        diag_scale = float(np.real(np.trace(gram)) / max(order, 1))
        reg = ridge_lambda * max(diag_scale, 1e-12) * np.eye(order, dtype=np.complex128)
        coeffs = np.linalg.solve(gram + reg, rhs)
        return coeffs.astype(np.complex128)

    @staticmethod
    def _solve_ridge_from_trajectories(
        h_obs_traj: np.ndarray,
        h_clean_traj: np.ndarray,
        *,
        order: int,
        history_length: int,
        horizon: int,
        ridge_lambda: float,
        traj_chunk: int = 256,
    ) -> np.ndarray:
        """Fit ``order`` complex AR coefficients directly from ``[N, T, F, Nt]`` trajectories.

        Computes the exact ``T x T`` temporal cross-correlation matrices in small
        trajectory chunks (``O(N*T*F*Nt)`` with minimal memory) and extracts the
        exact ``order x order`` Gram matrix and ``order`` RHS vector in O(T*order^2).
        """
        N, T, F, Nt = h_obs_traj.shape
        t_start_end = history_length - 1
        t_stop_end = T - horizon  # exclusive upper bound for t_end
        if t_stop_end <= t_start_end:
            raise ValueError(f"T={T} too short for L={history_length}, p={horizon}")
        if order > history_length:
            raise ValueError(f"AR order={order} exceeds history_length={history_length}")

        # Accumulate exact [T, T] temporal Gram matrices C_oo[t1, t2] = sum h_obs*(t1) h_obs(t2)
        c_oo = np.zeros((T, T), dtype=np.complex128)
        c_oc = np.zeros((T, T), dtype=np.complex128)
        for start in range(0, N, traj_chunk):
            end = min(start + traj_chunk, N)
            obs_m = np.transpose(h_obs_traj[start:end], (1, 0, 2, 3)).reshape(T, -1).astype(
                np.complex128, copy=False
            )
            cln_m = np.transpose(h_clean_traj[start:end], (1, 0, 2, 3)).reshape(T, -1).astype(
                np.complex128, copy=False
            )
            obs_conj = np.conj(obs_m)
            c_oo += obs_conj @ obs_m.T
            c_oc += obs_conj @ cln_m.T

        gram = np.zeros((order, order), dtype=np.complex128)
        rhs = np.zeros((order,), dtype=np.complex128)
        t_ends = np.arange(t_start_end, t_stop_end, dtype=np.int64)
        for i in range(order):
            ti = t_ends - i
            rhs[i] = np.sum(c_oc[ti, t_ends + horizon])
            for j in range(i, order):
                val = np.sum(c_oo[ti, t_ends - j])
                gram[i, j] = val
                if j != i:
                    gram[j, i] = np.conj(val)

        diag_scale = float(np.real(np.trace(gram)) / max(order, 1))
        reg = ridge_lambda * max(diag_scale, 1e-12) * np.eye(order, dtype=np.complex128)
        return np.linalg.solve(gram + reg, rhs).astype(np.complex128)

    def fit_from_trajectories(
        self,
        h_obs_traj: np.ndarray,
        h_clean_traj: np.ndarray,
        *,
        history_length: int,
        horizon: int,
        speeds_traj: np.ndarray | None = None,
    ) -> ComplexARPredictor:
        """Zero-copy training-split AR(K) fit directly on ``[N_tr, T, F, Nt]``."""
        self.coeffs_global = self._solve_ridge_from_trajectories(
            h_obs_traj,
            h_clean_traj,
            order=self.order,
            history_length=history_length,
            horizon=horizon,
            ridge_lambda=self.ridge_lambda,
        )
        self.coeffs_by_speed = {}
        if self.speed_conditioned:
            if speeds_traj is None:
                raise ValueError("speeds_traj is required when speed_conditioned=True.")
            spd = np.round(np.asarray(speeds_traj, dtype=np.float64), 4)
            for v in sorted(float(x) for x in np.unique(spd)):
                mask = np.isclose(spd, v, atol=1e-4)
                self.coeffs_by_speed[v] = self._solve_ridge_from_trajectories(
                    h_obs_traj[mask],
                    h_clean_traj[mask],
                    order=self.order,
                    history_length=history_length,
                    horizon=horizon,
                    ridge_lambda=self.ridge_lambda,
                )
        return self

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

    def _apply_coeffs(
        self,
        h_hist: np.ndarray,
        coeffs: np.ndarray,
        chunk_size: int = 4096,
    ) -> np.ndarray:
        N, _, F, Nt = h_hist.shape
        out = np.empty((N, F, Nt), dtype=np.complex64)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            hist_c = np.asarray(h_hist[start:end], dtype=np.complex128)
            acc = np.zeros((end - start, F, Nt), dtype=np.complex128)
            for k in range(self.order):
                acc += coeffs[k] * hist_c[:, -1 - k, :, :]
            out[start:end] = acc.astype(np.complex64)
        return out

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
