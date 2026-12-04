# Frozen Paper Tables (IEEE VTC2027-Fall Level A)

All numbers below are programmatically generated from verified CSV artifacts under `results/` on `data/cdl_full.npz` (4,000 CDL-C trajectories, 2,800/600/600 trajectory-ID split, $P_H = 3.4861$) and `data/cdl_a_test.npz` (600 CDL-A trajectories). MRT rates are reported at reference $\mathrm{SNR}_0 = 10\,\text{dB}$ ($\rho = 10 / P_H$).

## Table I. System, Channel, and Frozen Model Configuration

| Parameter | Frozen Value |
|---|---|
| Channel profiles | Train/Test: 3GPP TR 38.901 `CDL-C`; Zero-shot domain shift: `CDL-A` |
| Carrier / SCS / Subcarriers | `3.5 GHz` / `30 kHz` / `F = 16` contiguous (`subcarrier_stride = 1`, `450 kHz`) |
| Delay spread / Antennas | `300 ns` (`normalize_delays=True`, `normalize_ofdm_grid=False`) / BS `8`-ULA, UE `1`-omni |
| Sampling / Trajectory length | `1.0 ms` ($f_s = 1000\,\text{Hz}$) / `T = 64` frames |
| Speeds / Horizons | `0.5, 1.0, 2.0, 4.0 m/s` ($f_D \in [5.84, 46.70]\,\text{Hz}$) / $p \in \{1, 2, 4\}\,\text{ms}$ |
| Dataset split | `2,800` train / `600` val / `600` test (stratified by `trajectory_id`, zero overlap) |
| Frozen neural architectures | `param_matched_csi_gru` (`62,421` params) vs. `motion_gru_film` (`62,704` params, `+0.45%`), `residual=False` |
| Training budget | AdamW (`lr=1e-3 -> 1e-5` cosine), `batch_size=256`, `max_epochs=80`, `patience=10`, seeds `42, 43, 44` |

## Table II. 3-Seed Mainline & Short-Window Performance (`mean ± std`, seeds `42, 43, 44`)

| Regime | $L$ | Hist. SNR | $p$ (ms) | Last CSI (dB) | AR($L$) (dB) | Param-Matched CSI-GRU (dB) | **Motion-GRU FiLM (dB)** | $\Delta$NMSE (dB) | MRT Gap: PM $\to$ FiLM (bps/Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `std_L8_snr0` | 8 | 0 dB | 1 | -0.15 | -6.21 | -17.03 ± 0.02 | **-17.34 ± 0.04** | **+0.31** | `0.0317` → `0.0297` |
| `std_L8_snr0` | 8 | 0 dB | 2 | 0.02 | -5.28 | -15.60 ± 0.02 | **-16.00 ± 0.03** | **+0.40** | `0.0435` → `0.0401` |
| `std_L8_snr0` | 8 | 0 dB | 4 | 0.62 | -3.65 | -13.19 ± 0.01 | **-13.51 ± 0.03** | **+0.32** | `0.0757` → `0.0709` |
| `std_L8_snr15` | 8 | 15 dB | 1 | -13.63 | -15.46 | -27.06 ± 0.05 | **-27.40 ± 0.01** | **+0.34** | `0.0032` → `0.0030` |
| `std_L8_snr15` | 8 | 15 dB | 2 | -10.85 | -12.79 | -24.13 ± 0.09 | **-24.34 ± 0.03** | **+0.20** | `0.0061` → `0.0058` |
| `std_L8_snr15` | 8 | 15 dB | 4 | -6.41 | -8.55 | -19.09 ± 0.04 | **-19.40 ± 0.02** | **+0.30** | `0.0185` → `0.0176` |
| `short_L4_snr5` | 4 | 5 dB | 2 | -4.52 | -7.37 | -17.01 ± 0.02 | **-17.43 ± 0.04** | **+0.42** | `0.0304` → `0.0275` |
| `short_L4_snr5` | 4 | 5 dB | 4 | -3.00 | -4.90 | -13.58 ± 0.03 | **-14.03 ± 0.01** | **+0.45** | `0.0660` → `0.0598` |
| `short_L2_snr5` | 2 | 5 dB | 2 | -4.52 | -7.03 | -14.52 ± 0.02 | **-15.31 ± 0.01** | **+0.79** | `0.0442` → `0.0391` |
| `short_L2_snr5` | 2 | 5 dB | 4 | -3.00 | -4.83 | -10.29 ± 0.02 | **-11.30 ± 0.01** | **+1.01** | `0.1124` → `0.0950` |

## Table III. Generalization: Held-Out Speed (Interpolation & Extrapolation) and CDL-C → CDL-A Zero-Shot

| Suite | Regime | $p$ (ms) | Last CSI (dB) | AR($L$) (dB) | Param-Matched CSI-GRU (dB) | Motion-GRU FiLM (dB) | FiLM vs. PM (dB) | MRT Rate: PM / FiLM (Oracle) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `heldout_interp_2p0` | `L8_snr15` | 2 | -11.47 | -13.60 | -22.86 | -20.14 | `-2.72` | 6.0821 / 6.0771 (6.0892) |
| `heldout_interp_2p0` | `L8_snr15` | 4 | -7.23 | -9.14 | -17.27 | -15.55 | `-1.73` | 6.0669 / 6.0563 (6.0904) |
| `heldout_interp_2p0` | `L2_snr5` | 2 | -4.53 | -7.26 | -14.65 | -13.69 | `-0.95` | 6.0454 / 6.0427 (6.0863) |
| `heldout_interp_2p0` | `L2_snr5` | 4 | -3.27 | -5.27 | -10.21 | -9.15 | `-1.06` | 5.9855 / 5.9643 (6.0872) |
| `heldout_extrap_4p0` | `L8_snr15` | 2 | -7.35 | -6.74 | -14.11 | 0.96 | `-15.07` | 6.0615 / 3.9729 (6.0970) |
| `heldout_extrap_4p0` | `L8_snr15` | 4 | -2.16 | -1.69 | -7.09 | 2.21 | `-9.30` | 5.9537 / 3.8832 (6.0963) |
| `heldout_extrap_4p0` | `L2_snr5` | 2 | -3.36 | -4.79 | -9.63 | -5.41 | `-4.21` | 5.9908 / 5.5989 (6.1003) |
| `heldout_extrap_4p0` | `L2_snr5` | 4 | -0.53 | -1.46 | -4.51 | -2.66 | `-1.85` | 5.7764 / 5.1352 (6.0991) |
| `cross_profile_cdl_a_zeroshot` | `L8_snr15` | 2 | -10.42 | -12.33 | -20.08 | -20.77 | `+0.68` | 5.9270 / 5.9277 (5.9370) |
| `cross_profile_cdl_a_zeroshot` | `L8_snr15` | 4 | -5.92 | -8.06 | -16.16 | -16.57 | `+0.42` | 5.9136 / 5.9145 (5.9375) |
| `cross_profile_cdl_a_zeroshot` | `L2_snr5` | 2 | -4.23 | -6.72 | -12.59 | -13.43 | `+0.84` | 5.8937 / 5.8937 (5.9351) |
| `cross_profile_cdl_a_zeroshot` | `L2_snr5` | 4 | -2.66 | -4.48 | -8.90 | -9.91 | `+1.01` | 5.8575 / 5.8527 (5.9358) |

### Table III-B. Held-Out Speed Remediation: Discrete Unbounded FiLM vs. Continuous-Speed Bounded (`tanh`) FiLM (`p = 4 ms`, `62,704` params)

| Suite | Regime | PM CSI-GRU (Disc.) | Unbounded FiLM (Disc.) | PM CSI-GRU (Cont.) | **Bounded FiLM (Cont.)** | Cure Gain vs. Unbounded | Bounded FiLM vs. PM (Cont.) | MRT Rate: PM (Cont.) / Bounded FiLM (Oracle) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `heldout_interp_2p0` | `L8_snr15` | -17.27 | -15.55 | -19.70 | **-20.32** | `+4.78 dB` | `+0.62 dB` | 6.0746 / 6.0756 (6.0904) |
| `heldout_interp_2p0` | `L2_snr5` | -10.21 | -9.15 | -10.50 | **-10.72** | `+1.57 dB` | `+0.22 dB` | 5.9871 / 5.9904 (6.0872) |
| `heldout_extrap_4p0` | `L8_snr15` | -7.09 | 2.21 | -8.65 | **-6.49** | `+8.70 dB` | `-2.16 dB` | 5.9741 / 5.7930 (6.0963) |
| `heldout_extrap_4p0` | `L2_snr5` | -4.51 | -2.66 | -5.20 | **-2.01** | `-0.65 dB` | `-3.19 dB` | 5.7999 / 5.1458 (6.0991) |

## Table IV. Architecture & Motion-Use Ablations (`L = 8`, `SNR = 15 dB`, `seed = 42`)

| Variant | Params | $p=1$ NMSE (dB) | $p=2$ NMSE (dB) | $p=4$ NMSE (dB) | Notes |
|---|---:|---:|---:|---:|---|
| CSI-only GRU (`residual=True`) | 58,048 | -15.91 | -15.39 | -14.11 | Low-rank orthogonal noise floor (-16.25 dB) |
| CSI-only GRU (`residual=False`, Direct) | 58,048 | -26.99 | -23.89 | -18.88 | +4.77 to +11.09 dB over residual |
| Param-Matched CSI-GRU (Direct) | 62,421 | -27.01 | -24.04 | -19.11 | 62,421 params (-0.45% vs FiLM) |
| Motion-GRU Concat (Direct) | 62,448 | -27.03 | -24.06 | -19.09 | Additive late-fusion; ~0 dB gain |
| **Motion-GRU FiLM (Direct)** | 62,704 | -27.39 | -24.35 | -19.38 | Multiplicative speed gating |
| Motion-GRU FiLM (Motion-Shuffled) | 62,704 | -19.57 | -16.19 | -11.03 | -7.82 to -8.35 dB collapse proves speed use |

## Table V. Model Complexity & Single-Sample (`batch = 1`) Inference Latency (`L = 8`, 300 warm-up + 2,000 interleaved iters)

| Method | Params | MACs | FLOPs | CPU Pure (ms, p50 / mean / p95) | GPU Pure (ms, p50 / mean / p95) | GPU E2E w/ H2D+D2H (ms, p50 / mean / p95) | GPU Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ar8` | 16 | 4,096 | 8,192 | 0.004 / 0.004 / 0.004 | N/A | N/A | 0.00 |
| `param_matched_csi_gru` | 62,421 | 373,496 | 746,992 | 0.240 / 0.285 / 0.477 | 0.193 / 0.231 / 0.338 | 0.259 / 0.312 / 0.489 | 17.53 |
| `motion_gru_concat` | 62,448 | 348,432 | 696,864 | 0.292 / 0.338 / 0.557 | 0.337 / 0.428 / 0.622 | 0.464 / 0.514 / 0.715 | 17.52 |
| `motion_gru_film` | 62,704 | 349,008 | 698,016 | 0.363 / 0.481 / 0.715 | 0.432 / 0.563 / 0.922 | 0.484 / 0.612 / 1.027 | 17.52 |
