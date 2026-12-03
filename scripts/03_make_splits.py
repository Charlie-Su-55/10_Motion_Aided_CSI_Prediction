"""Create trajectory-isolated train/val/test splits and fit training-only normalizer.

Examples
--------
Generate splits & normalizer for the Week 1/2 smoke dataset::

    python scripts/03_make_splits.py --data data/cdl_smoke.npz --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import (
    make_trajectory_splits,
    save_split_manifest,
    verify_no_split_overlap,
)


def resolve_dataset_path(data_arg: Path) -> Path:
    if data_arg.is_file():
        return data_arg
    if data_arg.is_dir():
        for preferred in ("cdl_full.npz", "cdl_smoke.npz"):
            cand = data_arg / preferred
            if cand.is_file():
                return cand
        npz_files = sorted(data_arg.glob("*.npz"))
        if npz_files:
            return npz_files[0]
    raise FileNotFoundError(f"Could not locate an .npz dataset at: {data_arg}")


def default_output_dir(dataset_path: Path, seed: int) -> Path:
    stem = dataset_path.stem
    return dataset_path.parent / f"{stem}_splits_seed{seed}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create stratified trajectory-ID splits and training-only normalizer."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/cdl_smoke.npz"),
        help="Path to .npz dataset or directory containing .npz dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for splits.json and normalizer.json (defaults beside dataset).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train trajectory ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation trajectory ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test trajectory ratio.")
    parser.add_argument(
        "--held-out-speeds",
        type=float,
        nargs="*",
        default=None,
        help="Optional speeds routed strictly to the test split (Week 6 unseen-speed test).",
    )
    args = parser.parse_args()

    dataset_path = resolve_dataset_path(args.data)
    out_dir = args.out_dir if args.out_dir is not None else default_output_dir(dataset_path, args.seed)
    arrays, _ = load_csi_npz(dataset_path)

    speeds = arrays["speed"] if "speed" in arrays else None
    if speeds is None:
        import numpy as np

        speeds = np.linalg.norm(arrays["velocity"][:, 0, :], axis=-1)

    manifest = make_trajectory_splits(
        trajectory_id=arrays["trajectory_id"],
        speed=speeds,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        held_out_speeds=args.held_out_speeds,
        dataset_path=str(dataset_path),
    )
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))

    train_idx = manifest.indices_for("train")
    normalizer = ChannelNormalizer.fit(
        h_train=arrays["H"][train_idx],
        speed_train=speeds[train_idx],
    )

    splits_path = save_split_manifest(out_dir / "splits.json", manifest)
    norm_path = normalizer.save_json(out_dir / "normalizer.json")

    report = {
        "dataset_path": str(dataset_path),
        "splits_path": str(splits_path),
        "normalizer_path": str(norm_path),
        "seed": args.seed,
        "counts": {
            "train": len(manifest.train_indices),
            "val": len(manifest.val_indices),
            "test": len(manifest.test_indices),
        },
        "per_speed_counts": manifest.per_speed_counts,
        "normalizer": normalizer.to_dict(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
