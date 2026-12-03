"""Train lightweight CSI-only GRU (Week 3) and Motion-Aided Residual GRU (Week 4).

Examples
--------
Train ``csi_gru`` at horizon ``p=1`` on the full 4000-trajectory dataset::

    python scripts/04_train.py --config configs/train_gru.yaml --model csi_gru --data data/cdl_full.npz --splits-dir data/cdl_full_splits_seed42 --horizon 1 --lr 1e-3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_csi.channel.ofdm_adapter import load_csi_npz
from motion_csi.data.normalization import ChannelNormalizer
from motion_csi.data.splits import load_split_manifest, verify_no_split_overlap
from motion_csi.evaluation.beamforming import evaluate_mrt_beamforming
from motion_csi.evaluation.nmse import compute_nmse
from motion_csi.models.gru import CSIOnlyGRU
from motion_csi.models.motion_residual_gru import (
    MotionResidualGRU,
    build_param_matched_csi_gru,
)
from motion_csi.training.losses import DifferentiableDenormalizer
from motion_csi.training.trainer import (
    TrainConfig,
    VectorizedTrajectorySplit,
    predict_split_complex,
    train_model,
)


def resolve_torch_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device '{device_str}', but CUDA is unavailable.")
        return torch.device("cuda:0" if device_str == "cuda" else device_str)
    return torch.device(device_str)


def build_model_from_args(
    model_name: str,
    model_cfg: dict[str, Any],
) -> tuple[torch.nn.Module, dict[str, Any]]:
    name = model_name.strip().lower()
    if name in ("csi_gru", "gru_csi_only"):
        resolved = {
            "model_name": "csi_gru",
            "input_dim": int(model_cfg.get("input_dim", 256)),
            "proj_dim": int(model_cfg.get("proj_dim", 64)),
            "hidden_size": int(model_cfg.get("hidden_size", 64)),
            "num_layers": int(model_cfg.get("num_layers", 1)),
            "dropout": float(model_cfg.get("dropout", 0.0)),
            "residual": bool(model_cfg.get("residual", True)),
        }
        model = CSIOnlyGRU(
            input_dim=resolved["input_dim"],
            proj_dim=resolved["proj_dim"],
            hidden_size=resolved["hidden_size"],
            num_layers=resolved["num_layers"],
            dropout=resolved["dropout"],
            residual=resolved["residual"],
        )
        return model, resolved

    if name == "param_matched_csi_gru":
        resolved = {
            "model_name": "param_matched_csi_gru",
            "input_dim": int(model_cfg.get("input_dim", 256)),
            "proj_dim": int(model_cfg.get("proj_dim", 68)),
            "hidden_size": int(model_cfg.get("hidden_size", 67)),
            "num_layers": int(model_cfg.get("num_layers", 1)),
            "dropout": float(model_cfg.get("dropout", 0.0)),
            "residual": bool(model_cfg.get("residual", False)),
        }
        model = build_param_matched_csi_gru(
            input_dim=resolved["input_dim"],
            proj_dim=resolved["proj_dim"],
            hidden_size=resolved["hidden_size"],
            num_layers=resolved["num_layers"],
            dropout=resolved["dropout"],
            residual=resolved["residual"],
        )
        return model, resolved

    if name in ("motion_gru_concat", "motion_gru_film", "motion_gru"):
        fusion = "concat" if name == "motion_gru_concat" else "film"
        canonical = "motion_gru_concat" if fusion == "concat" else "motion_gru_film"
        resolved = {
            "model_name": canonical,
            "input_dim": int(model_cfg.get("input_dim", 256)),
            "proj_dim": int(model_cfg.get("proj_dim", 64)),
            "hidden_size": int(model_cfg.get("hidden_size", 64)),
            "num_layers": int(model_cfg.get("num_layers", 1)),
            "motion_embed_dim": int(model_cfg.get("motion_embed_dim", 16)),
            "fusion": fusion,
            "dropout": float(model_cfg.get("dropout", 0.0)),
            "residual": bool(model_cfg.get("residual", False)),
        }
        model = MotionResidualGRU(
            input_dim=resolved["input_dim"],
            proj_dim=resolved["proj_dim"],
            hidden_size=resolved["hidden_size"],
            num_layers=resolved["num_layers"],
            motion_embed_dim=resolved["motion_embed_dim"],
            fusion=fusion,
            dropout=resolved["dropout"],
            residual=resolved["residual"],
        )
        return model, resolved

    raise ValueError(
        f"Unsupported model '{model_name}'. Expected one of "
        "'csi_gru', 'param_matched_csi_gru', 'motion_gru_concat', 'motion_gru_film'."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train lightweight CSI prediction GRU models.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_gru.yaml"))
    parser.add_argument("--model", type=str, default="csi_gru")
    parser.add_argument("--data", type=Path, default=Path("data/cdl_full.npz"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/cdl_full_splits_seed42"))
    parser.add_argument("--horizon", type=int, default=None, help="Prediction horizon p (ms).")
    parser.add_argument("--history-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override.")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Minimum LR for cosine schedule.")
    parser.add_argument("--scheduler", choices=("cosine", "none"), default="cosine")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--proj-dim", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--motion-embed-dim", type=int, default=None)
    parser.add_argument("--residual", choices=("true", "false"), default=None)
    parser.add_argument("--noisy-history", choices=("true", "false"), default=None)
    parser.add_argument("--history-snr-db", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-tb", action="store_true", help="Disable TensorBoard logging.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)

    data_cfg = raw_cfg.get("data", {})
    model_cfg = dict(raw_cfg.get("model", {}))
    tr_cfg = raw_cfg.get("training", {})
    out_cfg = raw_cfg.get("output", {})

    if args.proj_dim is not None:
        model_cfg["proj_dim"] = args.proj_dim
    elif args.model.strip().lower() == "param_matched_csi_gru":
        model_cfg["proj_dim"] = 68
    if args.hidden_size is not None:
        model_cfg["hidden_size"] = args.hidden_size
    elif args.model.strip().lower() == "param_matched_csi_gru":
        model_cfg["hidden_size"] = 67
    if args.motion_embed_dim is not None:
        model_cfg["motion_embed_dim"] = args.motion_embed_dim
    if args.residual is not None:
        model_cfg["residual"] = args.residual == "true"

    seed = int(args.seed if args.seed is not None else raw_cfg.get("seed", 42))
    horizon = int(args.horizon if args.horizon is not None else data_cfg.get("prediction_horizon", 1))
    history_length = int(
        args.history_length if args.history_length is not None else data_cfg.get("history_length", 8)
    )
    noisy_history = (
        (args.noisy_history == "true")
        if args.noisy_history is not None
        else bool(data_cfg.get("noisy_history", True))
    )
    history_snr_db = float(
        args.history_snr_db if args.history_snr_db is not None else data_cfg.get("history_snr_db", 15.0)
    )
    lr = float(args.lr if args.lr is not None else tr_cfg.get("learning_rate", 1e-3))
    batch_size = int(args.batch_size if args.batch_size is not None else tr_cfg.get("batch_size", 64))
    max_epochs = int(args.max_epochs if args.max_epochs is not None else tr_cfg.get("max_epochs", 50))
    patience = int(
        args.patience if args.patience is not None else tr_cfg.get("early_stopping_patience", 8)
    )
    device_str = args.device if args.device is not None else str(raw_cfg.get("device", "cuda"))
    device = resolve_torch_device(device_str)

    arrays, _ = load_csi_npz(args.data)
    manifest = load_split_manifest(args.splits_dir / "splits.json")
    verify_no_split_overlap(manifest, expected_total=int(arrays["H"].shape[0]))
    normalizer = ChannelNormalizer.load_json(args.splits_dir / "normalizer.json")

    train_buf = VectorizedTrajectorySplit(
        arrays,
        manifest.indices_for("train"),
        normalizer,
        history_length=history_length,
        prediction_horizon=horizon,
        noisy_history=noisy_history,
        history_snr_db=history_snr_db,
        deterministic_noise=False,  # fresh calibrated AWGN each epoch during training
        noise_seed=12345,
        device=device,
    )
    val_buf = VectorizedTrajectorySplit(
        arrays,
        manifest.indices_for("val"),
        normalizer,
        history_length=history_length,
        prediction_horizon=horizon,
        noisy_history=noisy_history,
        history_snr_db=history_snr_db,
        deterministic_noise=True,  # fixed deterministic noisy val set shared with baselines
        noise_seed=12345,
        device=device,
    )
    test_buf = VectorizedTrajectorySplit(
        arrays,
        manifest.indices_for("test"),
        normalizer,
        history_length=history_length,
        prediction_horizon=horizon,
        noisy_history=noisy_history,
        history_snr_db=history_snr_db,
        deterministic_noise=True,  # fixed deterministic noisy test set shared with baselines
        noise_seed=12345,
        device=device,
    )

    model, resolved_model_cfg = build_model_from_args(args.model, model_cfg)
    train_cfg = TrainConfig(
        model_name=resolved_model_cfg["model_name"],
        seed=seed,
        device=str(device),
        history_length=history_length,
        prediction_horizon=horizon,
        noisy_history=noisy_history,
        history_snr_db=history_snr_db,
        fresh_train_noise=True,
        noise_seed=12345,
        batch_size=batch_size,
        max_epochs=max_epochs,
        early_stopping_patience=patience,
        learning_rate=lr,
        min_lr=float(args.min_lr),
        lr_scheduler=args.scheduler,
        weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
        grad_clip_norm=1.0,
        loss_eps=float(tr_cfg.get("eps", 1e-8)),
        use_tensorboard=not args.no_tb,
    )

    runs_root = Path(out_cfg.get("runs_dir", "runs"))
    lr_tag = f"{lr:.0e}".replace("+", "").replace("-0", "-")
    default_name = f"{resolved_model_cfg['model_name']}_p{horizon}_lr{lr_tag}_seed{seed}"
    run_dir = runs_root / (args.run_name if args.run_name else default_name)

    summary = train_model(
        model=model,
        train_buf=train_buf,
        val_buf=val_buf,
        normalizer=normalizer,
        config=train_cfg,
        run_dir=run_dir,
        extra_metadata={
            "dataset_path": str(args.data),
            "splits_dir": str(args.splits_dir),
            "model_config": resolved_model_cfg,
        },
    )

    # Evaluate best checkpoint on deterministic test split (NMSE + MRT @ 10 dB)
    denorm = DifferentiableDenormalizer(normalizer, half_dim=test_buf.half_dim).to(device)
    h_pred_te, h_true_te, _ = predict_split_complex(model, test_buf, denorm, batch_size=256)
    test_nmse = compute_nmse(h_pred_te, h_true_te)
    test_mrt10 = evaluate_mrt_beamforming(
        h_pred_te, h_true_te, snr_ref_db=10.0, train_mean_power=normalizer.train_mean_power
    )
    summary["test_nmse_linear"] = round(test_nmse["nmse_linear"], 6)
    summary["test_nmse_db"] = round(test_nmse["nmse_db"], 4)
    summary["test_mrt10_rate_bps_hz"] = round(test_mrt10["rate_bps_hz"], 6)
    summary["test_mrt10_oracle_rate_bps_hz"] = round(test_mrt10["oracle_rate_bps_hz"], 6)
    summary["test_mrt10_rate_gap_bps_hz"] = round(test_mrt10["rate_gap_bps_hz"], 6)

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
