# Project Instructions: Motion-Aided Lightweight CSI Prediction

## Canonical Plan & Project State
- Always read [docs/MSc_Motion_Aided_CSI_Prediction_VTC2027_Plan.md](docs/MSc_Motion_Aided_CSI_Prediction_VTC2027_Plan.md) before designing or implementing any new module, dataset, experiment, or paper section.
- Track project state in [ccfa.yaml](ccfa.yaml) (target venue: IEEE VTC2027-Fall Regular Paper; deadline `2027-02-01`; internal freeze `2027-01-25`).
- Apply `ccf-humanization` and `ccf-common` preflight rules from the installed `ccfa-skills` plugin. Never fabricate experimental numbers, claims, or citations.

## Local Environment & Hardware (`G:\` Self-Contained)
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8 via PyTorch).
- **Python Environment**: `G:\10_Motion_Aided_CSI_Prediction\.venv\Scripts\python.exe` (Python 3.11.18, `torch 2.11.0+cu128`, `sionna-no-rt 2.2.0`, `pytest 9.2.0`).
- **Package Management**: Use `uv add` / `uv sync` with `UV_CACHE_DIR=G:\env\uv\cache` and `UV_PYTHON_INSTALL_DIR=G:\env\uv\python`. Do not install packages to C: drive system Python.
- **Git**: `G:\env\Git\cmd\git.exe`. Never commit raw datasets (`data/`), checkpoints/logs (`runs/`), or `.venv/`.

## Core Scientific & Engineering Invariants
1. **Offline Channel Generation Only**: Use Sionna 2.x PHY (`sionna.phy.channel.tr38901.CDL`, `cir_to_ofdm_channel`) strictly for offline dataset generation. PyTorch training must only read saved tensors (`complex64 [N_trajectory, T=64, F=16, Nt=8]`), never call Sionna inside training steps.
2. **Physical Continuity Gate (Week 1 Go/No-Go)**: Generate all `T` time steps inside a single continuous CIR realization with fixed mobility speed. Validate temporal autocorrelation vs. lag and speed before training any neural network.
3. **Zero Data Leakage**: Split train/val/test strictly by **trajectory ID** before creating sliding windows. Compute normalization statistics on the training split only.
4. **Fair Baselines & Ablations**: Compare against `Last CSI`, `AR(2)`/linear extrapolation, and a parameter-matched `CSI-only GRU` (within ~5% parameter budget), plus motion-shuffle ablation. Report both NMSE (linear & dB) and single-user MRT beamforming rate.
5. **Scope Discipline**: Prioritize reproducible Level A (CDL-C + cross-profile CDL-A) results for VTC2027-Fall. Do not add heavy Transformers, MU-MIMO, RL, or Sionna RT before Level A is frozen.

## Current Milestone
- Completed: Repo scaffold, RTX 4060 CUDA + Sionna 2.2 verification (`scripts/00_check_env.py`, `tests/test_env_smoke.py`), GitHub `origin/main` sync.
- Next (Week 1): Implement `src/motion_csi/channel/sionna_cdl.py`, `src/motion_csi/channel/ofdm_adapter.py`, `scripts/01_generate_cdl_sequences.py`, `scripts/02_validate_sequences.py`, `tests/test_temporal_correlation.py`, and produce `data/cdl_smoke.npz`, `results/figures/temporal_correlation.png`, and `docs/DATASET_SPEC.md`.
