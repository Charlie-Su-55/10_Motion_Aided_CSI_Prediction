"""Offline generation of continuous-time Sionna 2.x CDL MISO-OFDM sequences.

Examples
--------
Generate the Week 1 200-trajectory smoke dataset::

    python scripts/01_generate_cdl_sequences.py --config configs/channel_cdl_small.yaml --split smoke

Generate both smoke and full datasets::

    python scripts/01_generate_cdl_sequences.py --config configs/channel_cdl_small.yaml --split all
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import save_csi_npz
from motion_csi.channel.sionna_cdl import (
    CDLChannelConfig,
    SionnaCDLGenerator,
    resolve_device,
)


def _get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return None


def _build_metadata(
    channel_cfg: CDLChannelConfig,
    *,
    split_name: str,
    num_trajectories: int,
    seed: int,
    device: str,
    batch_size: int,
    elapsed_seconds: float,
    speed_counts: dict[str, int],
) -> dict[str, Any]:
    import sionna
    import torch

    gpu_name = (
        torch.cuda.get_device_name(0)
        if device.startswith("cuda") and torch.cuda.is_available()
        else None
    )
    return {
        "schema_version": "1.0",
        "level": "Level-A",
        "split": split_name,
        "seed": int(seed),
        "num_trajectories": int(num_trajectories),
        "speed_counts": speed_counts,
        "batch_size": int(batch_size),
        "device": device,
        "gpu_name": gpu_name,
        "generation_seconds": round(float(elapsed_seconds), 4),
        "trajectories_per_second": round(float(num_trajectories) / max(elapsed_seconds, 1e-9), 2),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "sionna": getattr(sionna, "__version__", "unknown"),
            "numpy": np.__version__,
        },
        "channel_config": channel_cfg.to_dict(),
    }


def generate_and_save_split(
    generator: SionnaCDLGenerator,
    *,
    split_name: str,
    num_trajectories: int,
    output_path: Path,
    seed: int,
    batch_size: int,
    compressed: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    arrays = generator.generate_dataset(
        num_trajectories=num_trajectories,
        seed=seed,
        batch_size=batch_size,
    )
    elapsed = time.perf_counter() - t0

    unique_speeds, counts = np.unique(arrays["speed"], return_counts=True)
    speed_counts = {f"{float(v):.1f}": int(c) for v, c in zip(unique_speeds, counts)}

    metadata = _build_metadata(
        generator.config,
        split_name=split_name,
        num_trajectories=num_trajectories,
        seed=seed,
        device=generator.device,
        batch_size=batch_size,
        elapsed_seconds=elapsed,
        speed_counts=speed_counts,
    )
    saved_path = save_csi_npz(output_path, arrays, metadata=metadata, compressed=compressed)
    size_mib = saved_path.stat().st_size / (1024**2)

    summary = {
        "split": split_name,
        "output_path": str(saved_path),
        "file_size_mib": round(size_mib, 3),
        "H_shape": list(arrays["H"].shape),
        "H_dtype": str(arrays["H"].dtype),
        "velocity_shape": list(arrays["velocity"].shape),
        "speed_counts": speed_counts,
        "device": generator.device,
        "generation_seconds": round(elapsed, 4),
        "trajectories_per_second": round(num_trajectories / max(elapsed, 1e-9), 2),
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate offline continuous-time Sionna 2.x CDL MISO-OFDM sequences."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/channel_cdl_small.yaml"),
        help="Path to channel generation YAML config.",
    )
    parser.add_argument(
        "--split",
        choices=("smoke", "full", "all"),
        default="smoke",
        help="Dataset scale to generate: smoke (200), full (4000), or all.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output .npz path (only valid for --split smoke or full).",
    )
    parser.add_argument(
        "--num-trajectories",
        type=int,
        default=None,
        help="Optional override for number of trajectories.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for random seed (defaults to config seed).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="GPU/CPU batch size for Sionna CDL generation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Computation device ('auto', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--compressed",
        action="store_true",
        help="Write compressed .npz (smaller disk footprint, slower reload).",
    )
    args = parser.parse_args()

    if args.split == "all" and args.output is not None:
        parser.error("--output cannot be used with --split all.")

    with args.config.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)

    channel_cfg = CDLChannelConfig.from_yaml_dict(raw_cfg)
    dataset_cfg = raw_cfg.get("dataset", {})
    base_seed = int(args.seed if args.seed is not None else raw_cfg.get("seed", 42))
    device = resolve_device(args.device)
    generator = SionnaCDLGenerator(channel_cfg, device=device)

    jobs: list[tuple[str, int, Path, int]] = []
    if args.split in ("smoke", "all"):
        n_smoke = int(
            args.num_trajectories
            if args.num_trajectories is not None
            else dataset_cfg.get("num_trajectories_smoke", 200)
        )
        out_smoke = args.output if (args.output is not None and args.split == "smoke") else Path("data/cdl_smoke.npz")
        jobs.append(("smoke", n_smoke, out_smoke, base_seed))

    if args.split in ("full", "all"):
        n_full = int(
            args.num_trajectories
            if args.num_trajectories is not None
            else dataset_cfg.get("num_trajectories_full", 4000)
        )
        out_dir = Path(dataset_cfg.get("output_dir", "data/cdl_small"))
        out_full = args.output if (args.output is not None and args.split == "full") else (out_dir / "cdl_full.npz")
        # Offset full seed when running 'all' so smoke and full realizations are distinct
        full_seed = base_seed if args.split == "full" else (base_seed + 1000)
        jobs.append(("full", n_full, out_full, full_seed))

    results = []
    for split_name, n_traj, out_path, split_seed in jobs:
        summary = generate_and_save_split(
            generator,
            split_name=split_name,
            num_trajectories=n_traj,
            output_path=out_path,
            seed=split_seed,
            batch_size=args.batch_size,
            compressed=args.compressed,
        )
        results.append(summary)

    print(json.dumps({"generated": results}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
