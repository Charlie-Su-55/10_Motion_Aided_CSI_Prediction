"""Trajectory-level stratified train/val/test splitting with zero data leakage.

All splits are performed strictly on unique ``trajectory_id`` values BEFORE any
sliding-window extraction. Stratification by scalar speed ensures balanced
mobility coverage across train, validation, and test partitions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class SplitManifest:
    """Immutable record of trajectory-level dataset splits."""

    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_trajectory_ids: tuple[int, ...]
    val_trajectory_ids: tuple[int, ...]
    test_trajectory_ids: tuple[int, ...]
    per_speed_counts: dict[str, dict[str, int]]
    held_out_speeds: tuple[float, ...] = ()
    dataset_path: str | None = None

    def indices_for(self, split: str) -> np.ndarray:
        mapping = {
            "train": self.train_indices,
            "val": self.val_indices,
            "test": self.test_indices,
        }
        if split not in mapping:
            raise ValueError(f"Unknown split '{split}'. Expected one of 'train', 'val', 'test'.")
        return np.asarray(mapping[split], dtype=np.int64)

    def trajectory_ids_for(self, split: str) -> np.ndarray:
        mapping = {
            "train": self.train_trajectory_ids,
            "val": self.val_trajectory_ids,
            "test": self.test_trajectory_ids,
        }
        if split not in mapping:
            raise ValueError(f"Unknown split '{split}'. Expected one of 'train', 'val', 'test'.")
        return np.asarray(mapping[split], dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in (
            "train_indices",
            "val_indices",
            "test_indices",
            "train_trajectory_ids",
            "val_trajectory_ids",
            "test_trajectory_ids",
            "held_out_speeds",
        ):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SplitManifest:
        return cls(
            seed=int(raw["seed"]),
            train_ratio=float(raw["train_ratio"]),
            val_ratio=float(raw["val_ratio"]),
            test_ratio=float(raw["test_ratio"]),
            train_indices=tuple(int(x) for x in raw["train_indices"]),
            val_indices=tuple(int(x) for x in raw["val_indices"]),
            test_indices=tuple(int(x) for x in raw["test_indices"]),
            train_trajectory_ids=tuple(int(x) for x in raw["train_trajectory_ids"]),
            val_trajectory_ids=tuple(int(x) for x in raw["val_trajectory_ids"]),
            test_trajectory_ids=tuple(int(x) for x in raw["test_trajectory_ids"]),
            per_speed_counts=dict(raw["per_speed_counts"]),
            held_out_speeds=tuple(float(x) for x in raw.get("held_out_speeds", [])),
            dataset_path=raw.get("dataset_path"),
        )


def verify_no_split_overlap(
    manifest: SplitManifest,
    expected_total: int | None = None,
) -> None:
    """Assert strict pairwise disjointness of trajectory indices and IDs."""
    idx_sets = {
        "train": set(manifest.train_indices),
        "val": set(manifest.val_indices),
        "test": set(manifest.test_indices),
    }
    id_sets = {
        "train": set(manifest.train_trajectory_ids),
        "val": set(manifest.val_trajectory_ids),
        "test": set(manifest.test_trajectory_ids),
    }

    for name in ("train", "val", "test"):
        if len(idx_sets[name]) != len(getattr(manifest, f"{name}_indices")):
            raise ValueError(f"Duplicate indices detected inside split '{name}'.")
        if len(id_sets[name]) != len(getattr(manifest, f"{name}_trajectory_ids")):
            raise ValueError(f"Duplicate trajectory_ids detected inside split '{name}'.")

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        if not idx_sets[a].isdisjoint(idx_sets[b]):
            raise ValueError(f"Index leakage between '{a}' and '{b}' splits.")
        if not id_sets[a].isdisjoint(id_sets[b]):
            raise ValueError(f"Trajectory-ID leakage between '{a}' and '{b}' splits.")

    total_assigned = len(idx_sets["train"]) + len(idx_sets["val"]) + len(idx_sets["test"])
    if expected_total is not None and total_assigned != expected_total:
        raise ValueError(
            f"Split coverage mismatch: assigned {total_assigned} trajectories, expected {expected_total}."
        )


def _compute_stratum_counts(
    n_items: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int, int]:
    """Compute non-negative (n_train, n_val, n_test) summing to ``n_items``."""
    if n_items < 3:
        raise ValueError(
            f"Each speed stratum requires at least 3 trajectories for train/val/test, got {n_items}."
        )
    n_train = max(1, int(round(n_items * train_ratio)))
    n_val = max(1, int(round(n_items * val_ratio))) if val_ratio > 0 else 0
    if n_train + n_val >= n_items:
        n_train = max(1, n_items - n_val - 1)
    n_test = n_items - n_train - n_val
    if n_test < 1:
        n_test = 1
        if n_train > n_val:
            n_train -= 1
        else:
            n_val -= 1
    assert n_train + n_val + n_test == n_items
    return n_train, n_val, n_test


def make_trajectory_splits(
    trajectory_id: np.ndarray,
    speed: np.ndarray,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    held_out_speeds: Sequence[float] | None = None,
    dataset_path: str | None = None,
) -> SplitManifest:
    """Create deterministic speed-stratified splits by unique ``trajectory_id``.

    Parameters
    ----------
    trajectory_id:
        1D ``int64`` array of unique trajectory identifiers, shape ``[N]``.
    speed:
        1D ``float`` array of scalar speeds per trajectory, shape ``[N]``.
    train_ratio, val_ratio, test_ratio:
        Split proportions summing to ``1.0`` (applied to non-held-out speeds).
    seed:
        Deterministic RNG seed.
    held_out_speeds:
        Optional speeds routed exclusively to the ``test`` split (for Week 6
        unseen-speed generalization tests).
    dataset_path:
        Optional provenance string for the source dataset archive.
    """
    tid = np.asarray(trajectory_id, dtype=np.int64)
    spd = np.asarray(speed, dtype=np.float64)

    if tid.ndim != 1 or spd.ndim != 1 or tid.shape[0] != spd.shape[0]:
        raise ValueError(
            f"trajectory_id and speed must be 1D arrays of equal length, got {tid.shape} and {spd.shape}."
        )
    N = tid.shape[0]
    if np.unique(tid).size != N:
        raise ValueError("trajectory_id must contain strictly unique IDs.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}.")
    if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0:
        raise ValueError("train_ratio and test_ratio must be positive; val_ratio must be >= 0.")

    held_out = tuple(round(float(v), 4) for v in (held_out_speeds or ()))
    rounded_speeds = np.round(spd, 4)
    unique_speeds = sorted(float(v) for v in np.unique(rounded_speeds))

    rng = np.random.default_rng(int(seed))
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    per_speed_counts: dict[str, dict[str, int]] = {}

    for v in unique_speeds:
        stratum = np.where(np.isclose(rounded_speeds, v, atol=1e-4))[0]
        perm = rng.permutation(stratum)
        key = f"{v:.1f}"

        if any(abs(v - h) < 1e-3 for h in held_out):
            test_part = perm
            train_part = np.empty(0, dtype=np.int64)
            val_part = np.empty(0, dtype=np.int64)
        else:
            n_tr, n_va, _ = _compute_stratum_counts(len(perm), train_ratio, val_ratio)
            train_part = perm[:n_tr]
            val_part = perm[n_tr : n_tr + n_va]
            test_part = perm[n_tr + n_va :]

        train_idx.extend(int(i) for i in train_part)
        val_idx.extend(int(i) for i in val_part)
        test_idx.extend(int(i) for i in test_part)
        per_speed_counts[key] = {
            "total": int(len(perm)),
            "train": int(len(train_part)),
            "val": int(len(val_part)),
            "test": int(len(test_part)),
        }

    train_sorted = tuple(sorted(train_idx))
    val_sorted = tuple(sorted(val_idx))
    test_sorted = tuple(sorted(test_idx))

    manifest = SplitManifest(
        seed=int(seed),
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        train_indices=train_sorted,
        val_indices=val_sorted,
        test_indices=test_sorted,
        train_trajectory_ids=tuple(int(tid[i]) for i in train_sorted),
        val_trajectory_ids=tuple(int(tid[i]) for i in val_sorted),
        test_trajectory_ids=tuple(int(tid[i]) for i in test_sorted),
        per_speed_counts=per_speed_counts,
        held_out_speeds=held_out,
        dataset_path=dataset_path,
    )
    verify_no_split_overlap(manifest, expected_total=N)
    return manifest


def save_split_manifest(path: Path | str, manifest: SplitManifest) -> Path:
    """Write ``SplitManifest`` to a JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_split_manifest(path: Path | str) -> SplitManifest:
    """Load and validate ``SplitManifest`` from a JSON file."""
    in_path = Path(path)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    manifest = SplitManifest.from_dict(raw)
    verify_no_split_overlap(manifest)
    return manifest
