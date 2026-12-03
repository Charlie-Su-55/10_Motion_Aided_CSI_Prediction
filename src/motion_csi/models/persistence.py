"""B0 baseline: Last CSI (persistence) predictor."""

from __future__ import annotations

import numpy as np
import torch


class LastCSIPredictor:
    """Zero-parameter persistence predictor returning the latest observed CSI frame."""

    name: str = "last_csi"

    def predict(
        self,
        h_hist: np.ndarray | torch.Tensor,
        horizon: int = 1,
    ) -> np.ndarray | torch.Tensor:
        """Predict ``H[t+p]`` as ``H_obs[t]`` (last frame of ``h_hist``).

        Parameters
        ----------
        h_hist:
            Observed CSI history with shape ``[..., L, F, Nt]``.
        horizon:
            Unused; accepted for uniform predictor interface.
        """
        _ = horizon
        if isinstance(h_hist, torch.Tensor):
            if h_hist.ndim < 3:
                raise ValueError(f"Expected h_hist with >=3 dims [..., L, F, Nt], got {tuple(h_hist.shape)}")
            return h_hist[..., -1, :, :].clone()
        arr = np.asarray(h_hist)
        if arr.ndim < 3:
            raise ValueError(f"Expected h_hist with >=3 dims [..., L, F, Nt], got {arr.shape}")
        return arr[..., -1, :, :].copy()
