"""Dataset loading, trajectory-level splits, and training-only normalization."""

from motion_csi.data.dataset import CSISequenceDataset, build_noisy_trajectories
from motion_csi.data.normalization import ChannelNormalizer, add_complex_awgn
from motion_csi.data.splits import (
    SplitManifest,
    load_split_manifest,
    make_trajectory_splits,
    save_split_manifest,
    verify_no_split_overlap,
)

__all__ = [
    "CSISequenceDataset",
    "ChannelNormalizer",
    "SplitManifest",
    "add_complex_awgn",
    "build_noisy_trajectories",
    "load_split_manifest",
    "make_trajectory_splits",
    "save_split_manifest",
    "verify_no_split_overlap",
]
