# 硕士毕设与 VTC2027-Fall 投稿研究计划

## Motion-Aided Lightweight Channel Prediction for Mobile Industrial Devices

**中文题目：** 面向移动工业设备的运动信息辅助轻量化无线信道预测  
**讨论版本：** v1.0 / 2026-12-01  
**学生背景：** 电气工程与自动化；以 Python / PyTorch 为主要开发工具  
**计算资源：** 优先适配单张游戏本 NVIDIA GPU（建议显存 6–8 GB；4 GB 则缩小数据与批大小）；不依赖 H100  
**论文目标：** IEEE VTC2027-Fall Regular Paper，官方截止 **2027-02-01**  
**毕设目标：** 约 10 个月；VTC 投稿是提前的科研冲刺，不取代完整硕士学位论文

> **一句话解释：** 移动机器人在工厂中运动时，无线信道会随时间改变。如果基站只知道几毫秒之前的信道，通信质量可能下降。我们尝试让一个小型神经网络同时“看”历史无线信道和机器人的运动信息，预测未来信道，帮助基站更好地通信。

---

## 0. 投稿节点与研究边界

- **VTC2027-Fall**：日本大阪；Regular Paper 截止日期 **2027 年 2 月 1 日**。官方征稿页面：<https://events.vtsociety.org/vtc2027-fall/call-for-papers/>。
- 正式论文邀请 **5 页**，接受最多 **7 页**的 full paper；超过 5 页需要支付额外版面费，具体以投稿网站最终要求为准。
- 2026-12-01 到截稿日约 **62 天**。所以 **12 月–1 月必须以可复现的主结果为唯一优先级**，不扩展到复杂大规模 MU-MIMO、Sionna RT 完整工业场景、RL 控制或 CSI feedback 联合训练。
- **重要事实：** 已有基于 LSTM / GRU 的信道预测论文，也已有利用位置辅助信道估计的研究。因此“GRU + 速度信息”本身不是可靠的新颖性保证；真正投稿前必须基于最新相关工作明确差异并做强基线比较。若显著增益无法复现，应保留优秀毕设成果、诚实调整投稿目标。

## 1. 为什么值得研究？

### 1.1 一个简单例子

工厂 AGV（自动导引车）每隔一小段时间报告一次无线信道。基站用这些信息选择下行传输方式。但是 AGV 继续移动后，之前报告的信道逐渐过时（channel aging）。

**传统做法：** 直接使用旧 CSI 或仅利用历史 CSI 预测。  
**本题思路：** 既然 AGV 可能提供速度、方向或位移估计，能不能把它们作为额外线索，用更小的模型得到更好的短期 CSI？

### 1.2 本次研究的核心问题

1. 在相同历史 CSI 和相同参数预算下，加入**可观测运动信息**是否能提高未来 CSI 预测准确率？
2. 在**未见过的速度或运动轨迹**上，这种改进还能成立吗？
3. 改善预测 NMSE 能否转化成实际通信收益，例如 SISO beamforming gain 或单用户 MISO 速率？
4. 是否有一个参数量很小、普通游戏本就能训练的解决方案？

### 1.3 希望提出的论文主张（待实验验证）

> 在固定小模型计算预算下，显式的运动信息与历史 CSI 互补，可以在有限观察窗口和不同预测时距下缓解 CSI aging；有效性应通过未见轨迹测试和通信任务指标共同验证。

**不能预先写成已经被证实的结果。**

---

## 2. 系统模型：先做简单但严格的版本

### 2.1 主场景（VTC 最小可投稿版本）

- 一个固定基站（BS），一个移动单天线 AGV/UE。
- BS：**8 天线 ULA**，UE：1 根天线（单用户 MISO-OFDM）。
- 载波 **3.5 GHz**，子载波间隔 **30 kHz**。
- 只保留 **16 个等间隔抽取的子载波 / 频率采样点** 作为预测输入；评估时保持相同选择，不要偷偷换带宽或频率范围。
- Sionna **CDL-C** 起步，之后至少测试一种不同 CDL profile（例如 CDL-A）；延迟扩展建议先用 **300 ns**，并进行一次敏感性测试。
- 速度集合：`0.5, 1, 2, 4 m/s`（演示性设定；4 m/s 较快，可作为强运动场景，而非声称所有工厂 AGV 都如此行驶）。
- CSI 采样周期初步取 **1 ms**，输入历史窗口 `L=8` 个时间采样，预测步长 `p=1, 2, 4`（即约 1、2、4 ms）。
- 每条轨迹长度 `T=64` 个采样点作为初始选择，之后依据时间相关性与实验可辨识程度调整。
- 假设上报的历史 CSI 有噪声：提供 oracle-history（上界性诊断）和 noisy-history（实际主结果）；未来真值 CSI 只作标签。

> 注意：Sionna CDL 中一次生成的路径系数随时间演化，可以形成**短时连续**的 fading sequence；但标准 CDL 并不自然给出 “同一 AGV 的二维位置改变导致几何路径/遮挡变化” 的完整对应关系。为了让运动信息具有物理意义，必须清楚定义运动量如何进入信道生成过程，见 2.3。

### 2.2 数据接口与张量形状

建议保存为（在训练前固定）：

```text
H:          complex64 [N_trajectory, T, N_subcarrier=16, N_bs_ant=8]
velocity:   float32   [N_trajectory, T, 2]   # vx, vy (m/s)
position:   float32   [N_trajectory, T, 2]   # optional, 仅在空间一致的场景中使用
trajectory_id: int64  [N_trajectory]
scenario_id:   int64  [N_trajectory]
```

训练数据例子：以过去 8 帧 CSI 和过去 8 帧速度为输入，预测第 9 帧或更远的 CSI。网络不应读取目标时间之后的轨迹信息、真实 CSI 或任何 oracle path parameters。

输入 CSI 展开实部/虚部，再做仅依赖训练集的标准化；**验证集和测试集使用训练集均值/方差**。保存归一化参数，评估时逆变换后计算 NMSE/通信性能。

### 2.3 数据集必须分为两种可信层级

#### Level A：Sionna PHY 时变 CDL（必须完成）

- 在**同一次 CIR realization 内**生成多个时间采样点，固定运动速度、方向和时变路径相位演化；用 `cir_to_ofdm_channel` 得到时间序列频域 CSI。
- 可将速度作为 Doppler 参数的来源，进行速度条件实验。**首先验证速度、方向变量是否真的改变了目标 CSI 的统计规律**，否则运动辅助输入是无意义的伪特征。
- 如果实现只能设置 `speed` 而无法严格绑定独立的 `vx, vy` 与 UE/路径几何，则 Level A 只使用**标量速度 speed** 作为运动辅助信息；不声称二维位置信息驱动预测。
- 禁止每个时刻重新初始化 CDL 再拼接成“轨迹”；禁止让位置标签与信道完全独立却声称 position-aided prediction。
- 可进行短时间平稳模型研究，并在论文里明确限制：不存在真实工业遮挡/转弯时变几何。

#### Level B：运动学一致的二维轨迹 + Sionna RT（有条件才做）

- 仅在 12 月前两周 Level A 已经稳定时考虑。
- 用 Sionna RT 的固定几何场景，按 AGV 的连续位置采样并生成随位置变化的路径或信道；可设计直线行驶和转弯，但必须检查位置/时间/相位一致性。
- **RT 数据先离线预生成小规模数据集**，训练只读取文件。不要在每次 PyTorch training step 内执行 RT。
- 如果场景、GPU 资源或 RT 环境复杂度过高，**取消 Level B，不影响毕设基础交付**，但须在 VTC 论文里降低有关“运动方向/位置辅助”的主张。

**关键技术关口：** 第一周就画出时间自相关 `|E[h(t)h*(t+Δ)]|`、不同速度的衰落曲线，并验证独立轨迹彼此不重复。若信道序列没有合理的时间相关性，后续训练全部暂停。

---

## 3. 方法设计：从简单 baseline 到小创新

### 3.1 输入、输出

记 `H[t-L+1:t]` 为历史 CSI；`m[t-L+1:t]` 为历史运动状态（最小版仅 speed）。预测 `H[t+p]`：

```text
历史 CSI ──→ 小型线性投影 ──→ GRU ──→ 未来 CSI
                                      ↑
历史运动信息 ──→ 小型 MLP ──────────────┘
```

建议最初采用**在 GRU 输出端融合运动 embedding**的 late fusion。相比复杂 cross-attention，它更容易解释、调试和写消融实验。

### 3.2 必须实现的对照组

| 代号 | 方法 | 目的 | 是否训练 |
|---|---|---|---|
| B0 | Last CSI（保持最新一次观测） | Channel aging 基础下界 | 否 |
| B1 | 线性外推 / AR(2) | 简单时序统计基线 | 否/小规模拟合 |
| B2 | 小 GRU（仅历史 CSI） | 最重要的公平 ML 基线 | 是 |
| B3 | 小 GRU + speed embedding | 最小提案 | 是 |
| B4 | 小 GRU + velocity / motion features | **仅**在数据生成对方向敏感且物理一致时启用 | 是 |
| B5 | Oracle current CSI | 通信性能上界，不是可实现预测器 | 否 |

**强制公平性：** B2 与 B3 参数量尽量接近（例如相差不超过 5%），训练数据、学习率搜索预算、随机种子和推理时的可用信息一致；如果 fusion 带来更多参数，加入一个 **parameter-matched CSI-only GRU**。论文绝不只和 Last CSI 比较。

### 3.3 主提案：Motion-Aided Residual GRU（建议，但需消融验证）

轻量结构：

1. 将复数 CSI `H` 展成实部、虚部，形状为 `[B, L, 2*16*8=256]`。
2. `Linear(256, 64)` 提取 CSI 特征。
3. `GRU(input_size=64, hidden_size=64, num_layers=1)` 学习短时演化。
4. `MLP(speed_history_summary → 16)` 生成运动 embedding。
5. 拼接后使用 `Linear(64+16, 256)` 预测 CSI **增量** `ΔH`。
6. 最终输出 `H_hat[t+p] = H_last + ΔH`。

**对照残差机制：** 还需要一版直接预测 `H_hat` 的网络；如果残差版无益，不要强行宣传。

可试一个小且清楚的变体：用速度调节残差幅度 `α(speed,p)`，同时显式输入预测时距 `p`。这可能构成速度感知残差校正，但要比较是否只是更多参数带来的收益。

建议 **单步长模型作为主实验**；多步长共享模型是额外扩展。不要在前期同时训练多个复杂架构。

### 3.4 损失函数

起步只用稳定的 CSI NMSE 对应样本加权 MSE：

`L = mean_b [ ||H_hat_b - H_b||_F² / (||H_b||_F² + eps) ]`

训练中 `eps=1e-8`，要统计极小信道能量样本以防数值异常。正式结果报告总体 NMSE（线性值和 dB），以及逐轨迹/逐速度分组结果。不要混用两种不同的 NMSE 聚合定义。

可选方向（只能在主模型稳定后做）：`L = NMSE + λ * (1 - normalized_beamforming_gain)`；但不要把新 loss 和新网络同时更改，否则无法归因。

---

## 4. 预测好不好：不只看 NMSE

### 4.1 指标一：预测 NMSE

`NMSE = Σ||H_hat-H||² / Σ||H||²`

展示 `10 log10(NMSE)`，越低越好；同时分速度、预测时距和输入 SNR 报告。

### 4.2 指标二：波束成形质量（最建议）

对每个子载波以预测 CSI 设计单位范数单用户 MRT 波束：

`w_hat = conj(h_hat) / ||h_hat||`（具体行/列向量及共轭约定须与现有代码统一）。

以**真实未来信道**计算有效接收 SNR：

`SNR_eff = ρ * |h_true^T w_hat|²`；`R = mean_subcarrier log2(1 + SNR_eff)`。

全部方法使用同一个 `ρ`、发射功率、噪声和信道归一化规范。与 Last CSI 和 Oracle current CSI 比较。这个指标不需要复杂 MU-MIMO，也能直接展示对通信性能的价值。

### 4.3 可选指标三：复杂度

参数量、单样本推理时延（CPU/GPU 分开）、峰值显存和推理 FLOPs/MACs（可测则报告）。使用 warm-up + 多次测量，区分数据拷贝时间和模型推理时间。

### 4.4 必须有的消融

- No motion vs speed-aided；
- 直接预测 vs residual prediction；
- `L = 4/8/16` 历史窗口；
- `p = 1/2/4` 时距；
- seen speed vs held-out speed；
- perfect-history vs noisy-history；
- CDL-C training → CDL-A testing（domain shift，解释可能更大）；
- motion feature shuffled（验证模型有没有真的使用运动信息）。

**严禁数据泄漏：** 按**完整 trajectory ID**划分训练/验证/测试，再做滑动窗口。不能先切窗口再随机划分。

---

## 5. 代码工程规划

建议新建**独立仓库** `10_Motion_Aided_CSI_Prediction`，不要直接改坏 03_PRECODER 或 07_Uplink 的主训练环境。优先复制少量经确认可复用的逻辑，遵守原项目许可证和版本记录。

```text
10_Motion_Aided_CSI_Prediction/
├── README.md
├── pyproject.toml                  # 或 requirements.lock；固定版本
├── configs/
│   ├── channel_cdl_small.yaml
│   ├── train_gru.yaml
│   └── evaluate.yaml
├── scripts/
│   ├── 00_check_env.py
│   ├── 01_generate_cdl_sequences.py
│   ├── 02_validate_sequences.py
│   ├── 03_make_splits.py
│   ├── 04_train.py
│   ├── 05_evaluate.py
│   └── 06_make_figures.py
├── src/motion_csi/
│   ├── channel/
│   │   ├── sionna_cdl.py          # 使用 Sionna 的连续时间 CIR
│   │   └── ofdm_adapter.py        # 映射到统一频域 CSI 格式
│   ├── data/
│   │   ├── dataset.py
│   │   ├── normalization.py
│   │   └── splits.py
│   ├── models/
│   │   ├── persistence.py
│   │   ├── linear_ar.py
│   │   ├── gru.py
│   │   └── motion_residual_gru.py
│   ├── training/
│   │   ├── trainer.py
│   │   └── losses.py
│   └── evaluation/
│       ├── nmse.py
│       ├── beamforming.py
│       └── complexity.py
├── tests/
│   ├── test_temporal_correlation.py
│   ├── test_no_leakage.py
│   ├── test_shape_and_gradients.py
│   └── test_beamforming_oracle.py
├── data/                          # gitignore 原始大数据集
├── runs/                          # gitignore checkpoints/logs
├── results/
│   ├── metrics.csv
│   └── figures/
└── paper/
    └── main.tex
```

### 5.1 与现有 project 的复用边界

| 来源 | 建议复用 | 不建议照搬 |
|---|---|---|
| `03_PRECODER` | CDL/OFDM 参数约定、信道频域格式、评估风格、可选 beamforming 指标 | 大型 UE/BS Transformer、联合 FDMA-AS 网络、复杂多用户 loss |
| `07_Uplink` | Sionna 初始化经验、导频/CSI 有噪声的生成方式、测试工具 | 完整 EP/GEPNet 检测和 LDPC/PUSCH pipeline |
| `08_PilotAware_CSI` | 可选 LS/MMSE CSI 估计模块（后期） | SIP 联合优化、多个训练 arm |
| 新仓库 | 时序数据管线、motion-conditioned GRU、独立测试和论文图表 | 与主项目共享可修改状态 |

**重要：** 以上是“按项目研究内容提出的复用目标”，不是已核对的文件路径。实施前先检查实际 repo 目录、输入输出 shape、归一化、Sionna/PyTorch 版本及许可证；不要猜测现成函数名。

### 5.2 建议依赖

- Python 3.11（先确认具体 Sionna 发行版兼容性；不要求死守版本）。
- Sionna PHY（官方 2.x API；不混用旧版 `sionna.channel` 和新版 `sionna.phy.channel`）。
- PyTorch（与本机 NVIDIA 驱动/CUDA wheel 对应）。
- NumPy、SciPy、Matplotlib、Pandas、PyYAML、TensorBoard、pytest。
- **训练前将 `pip freeze` 和 GPU 驱动环境写入实验元数据**。Sionna 某些功能栈与平台有专门依赖，必须先运行 smoke test。

### 5.3 CLI 契约（规划命令，脚本尚未实现）

```bash
python scripts/00_check_env.py
python scripts/01_generate_cdl_sequences.py --config configs/channel_cdl_small.yaml --split all
python scripts/02_validate_sequences.py --data data/cdl_small
python scripts/03_make_splits.py --data data/cdl_small --seed 42
python scripts/04_train.py --config configs/train_gru.yaml --model csi_gru --seed 42
python scripts/04_train.py --config configs/train_gru.yaml --model motion_gru --seed 42
python scripts/05_evaluate.py --run-dir runs/motion_gru_seed42
python scripts/06_make_figures.py --metrics results/metrics.csv
```

命令是**下一阶段的开发目标**，不是当前仓库中已可运行的指令。

---

## 6. 游戏本训练预算：必须严格控制规模

### 6.1 训练尺寸建议

| 项目 | 建议初值 |
|---|---|
| GPU | RTX 3060/4050/4060 Laptop 等 NVIDIA GPU，**6–8 GB VRAM** 最舒服 |
| 模型 | 1 层 GRU，hidden=64，先控制在几十万参数以内 |
| 输入 | `L=8, F=16, Nt=8`，实虚分开 |
| batch | 64 起步；显存不足改 32/16 |
| 训练 | 30–50 epochs 上限；early stopping patience=8 |
| 优化器 | AdamW，学习率 `1e-3` 起步 |
| 随机种子 | 调试用 1 个；论文主结果建议 3 个 |
| 数据预生成 | 先 200 条轨迹 smoke test；后扩大到 2,000–10,000 条，按磁盘/生成速度调整 |
| 载入 | 离线数据 + memmap/HDF5/NPZ 分块，避免一次加载整个高维大数组 |

### 6.2 如何估计显存与磁盘占用

一个 `T=64, F=16, Nt=8` 的 `complex64` 轨迹原始 CSI 为 `64*16*8*8 = 65,536 bytes ≈ 64 KiB`。10,000 条约 **625 MiB 的原始 CSI**，还未计运动信息、数据副本、索引、压缩格式与模型激活。使用按需窗口采样，**不要先将所有重叠窗口复制成新数据集**。

训练这类小 GRU 通常比生成几何级 RT 信道便宜得多。这里不虚构具体每 epoch 时长：须以学生的实际 GPU、Sionna 数据生成吞吐和存储速度跑 benchmark 决定最终规模。

### 6.3 分级执行与降配

- **CPU/无独显**：验证数据读取、最小网络、10 条轨迹及测试；不跑大训练。
- **4 GB GPU**：`F=8, Nt=4, hidden=32, batch=16`，先证明系统正确。
- **6–8 GB GPU**：默认 `F=16, Nt=8, hidden=64, batch=64`；必要时 batch=32。
- **12 GB 及以上**：可以扩大数据或多 seed，但不应自动增加网络复杂度。

**最省资源的关键是：Sionna 只负责离线生成信道；训练只使用保存好的张量，不在每步调用 Sionna。**

---

## 7. 2026-12-01 至 2027-02-01：VTC 冲刺计划

### Week 1｜12/01–12/07：建立工程与验证时序信道

- 创建独立 repo，锁定环境，跑通 Sionna 时变 CDL 生成。
- 产生 200 条轨迹，输出一条复数信道的实部/虚部、幅度随时间变化图。
- **检查时间自相关随 lag 和 speed 的变化；验证速度影响真实存在。**
- `pytest` 保证 shape、seed、训练测试隔离。

**交付：** `cdl_smoke.npz`、`temporal_correlation.png`、`DATASET_SPEC.md`。  
**Go/No-Go：** 如果无法构造可信时序序列，暂不进入 GRU，先修生成器。

### Week 2｜12/08–12/14：完成无学习 baseline

- 实现 Last CSI 与 AR/线性外推。
- 建立训练/验证/测试按完整轨迹隔离的数据划分。
- 先完成 NMSE + MRT beamforming 的小规模评估。
- 建立不同 speed 和 horizon 的误差曲线。

**交付：** baseline CSV 和第一套可重复图；确认 `oracle CSI ≥ 使用旧/预测 CSI 的单用户 MRT 速率`（数值容差内）。

### Week 3｜12/15–12/21：CSI-only GRU

- 实现轻量 GRU，使用历史 noisy CSI 训练。
- 做一个受限的小学习率搜索；验证模型是否超过 Last CSI 与线性预测。
- 保存训练曲线、最优模型、config、seed。

**交付：** `gru_csi_only` 的复现实验表；模型不能有效学习时先检查数据规模/归一化/损失。

### Week 4｜12/22–12/28：引入运动信息

- 实现 `Motion-Aided Residual GRU`，首先用 **speed**，不要同时引入 position/heading。
- 在 parameter-matched 的设置下公平对比 CSI-only GRU。
- 做 motion-shuffle ablation，核查增益确实来自 motion 而非额外参数。

**交付：** 第一张核心结果图 `NMSE vs prediction horizon` 和一张 ablation 表。  
**Go/No-Go：** 若运动辅助无明确收益，分析原因并考虑收窄主张，而不是修改数据以制造差异。

### Week 5｜12/29–01/04：鲁棒性与通信任务

- 速度 `0.5/1/2/4 m/s`，时距 `1/2/4`，至少两档历史 CSI 估计噪声。
- 评价 beamforming rate 与 oracle gap。
- 固定主架构，不再做结构性大改动。

**交付：** `rate_vs_horizon.pdf`、`nmse_vs_speed.pdf`、综合指标 CSV。

### Week 6｜01/05–01/11：强基线、公平性与泛化

- 3 seeds；held-out speed 与跨 CDL profile 测试。
- 核对数据泄漏、SNR 归一化、模型参数与调参预算。
- 结果如果不稳，优先报告可信结论；不要引入新 Transformer。

**交付：** frozen result table、完整实验配置。

### Week 7｜01/12–01/18：撰写论文 v1

- 完成英文引言、系统模型、方法、主要实验、局限性。
- 绘制简洁系统框图。
- 补至少 3 篇直接相关工作进行差异对照；务必查阅发表版本，而非仅凭标题判断。

**交付：** 一份完整 5 页初稿。此时**不再新增重要算法**。

### Week 8｜01/19–01/25：论文审稿式自检

- 检查 “position-aided” 是否被实际数据支持；不支持就仅写 motion/speed-aided。
- 核查误差棒、随机种子、公平基线、训练/测试划分、硬件与复杂度。
- 完成通信收益和局限性讨论。

**交付：** VTC 接近最终的 PDF、代码 commit、可复现结果包。

### Final Week｜01/26–02/01：最终投稿

- 修正排版，核实最新会议模板、页数与作者信息。
- 提前完成提交，不把最后一天用于训练新模型。
- 保存最终提交 PDF、代码 commit hash 和 submission receipt。

**建议内部冻结日期：2027-01-25。正式截止日期：2027-02-01。**

---

## 8. 投稿最小结果包：必须产出的图表

### Figure 1：系统与网络示意图

过去 CSI + speed → 小 GRU → future CSI → MRT → future-channel evaluation。

### Figure 2：预测 NMSE vs. 预测时距

至少 `Last CSI / AR / GRU-only / Motion-GRU` 四组；主场景固定 noise 和 speed（或速度混合测试集）。

### Figure 3：单用户速率 vs. 预测时距

同一信道 realization 下比较 Last CSI、GRU-only、Motion-GRU、perfect future CSI。

### Figure 4：运动速度泛化或输入噪声鲁棒性

优先 held-out speed；次选不同历史 CSI SNR。不要为了视觉效果塞太多曲线。

### Table I：系统和训练配置

CDL、fc、SCS、速度、采样周期、天线数、窗口、horizon、模型参数、训练集划分。

### Table II：消融与模型复杂度

No-motion / Motion / motion-shuffled / param-matched / residual on/off + params + latency。

**VTC 核心审稿问题：**

1. 运动信息是不是接收端真的可获得？是否需要额外信令？
2. 仿真是否真正生成与运动参数一致的连续时变信道？
3. 你是否只是用更多网络参数得到更好效果？
4. 与线性预测、GRU-only 是否公平？
5. NMSE 改善有没有真正提升通信性能？
6. 2 月前工作完成度和 novelty 是否足以支撑 regular paper？

---

## 9. 论文建议结构与标题

### 暂定英文标题

**Lightweight Motion-Aided CSI Prediction for Mobile Industrial MISO-OFDM Systems**

若真实实验只能使用标量 speed，可更准确写成：

**Speed-Aware Residual GRU for Short-Horizon CSI Prediction in Mobile MISO-OFDM**

### 五页内容安排（供写作，不是硬性配额）

1. **Introduction + Related Work**：问题、现有方法、研究差距、明确贡献。
2. **System and Mobility-Consistent Channel Model**：定义数据采样、可观测信息、预测任务。
3. **Lightweight Motion-Aided Predictor**：模型结构、训练、参数量。
4. **Experiments**：Sionna 设置、baseline、公平性、NMSE、beamforming rate、消融。
5. **Generalization + Conclusion**：held-out speed、复杂度、局限性和总结。

### 可以写的贡献（在证据成立后）

- 构造并验证一套可复现的速度条件时序 MISO-OFDM 预测基准，区分真实可用运动信息与 oracle 信息；
- 设计轻量的 motion-conditioned residual predictor，并在参数匹配下评估其贡献；
- 将预测 NMSE 与面向未来信道的 beamforming throughput 联结起来，展示性能与复杂度的实际权衡。

**不要在未证实前声称“首次引入运动信息预测 CSI”或“首次提出 GRU channel prediction”。**

---

## 10. 两个月以后：剩余硕士毕设的拓展计划

| 时间 | 工作 | 预期成果 |
|---|---|---|
| 2027 年 2–3 月 | 复盘 VTC 结果，完善理论背景和误差分析 | 规范化实验与论文综述 |
| 2027 年 4–5 月 | 引入更现实的轨迹，例如加速、转弯、停走、不同速度偏差；如资源允许尝试 Sionna RT | 更接近工业移动场景的数据集 |
| 2027 年 6 月 | 对比 speed、velocity、position 等不同可观测信息，分析带宽与额外反馈代价 | 运动信息消融与实用性讨论 |
| 2027 年 7 月 | 尝试轻量 online adaptation，或者简单动态 CSI 更新周期（**二选一**） | 一个扩展实验章节 |
| 2027 年 8–9 月 | 整合全部消融、敏感性、模型大小与鲁棒性结果 | 硕士论文主要实验章节 |
| 2027 年 9–10 月 | 写论文、代码归档、复现与答辩准备（按实际学校毕业节点调整） | 完整 MSc thesis 和可复现仓库 |

### 最低毕业标准（不以 VTC 录用为条件）

- 有物理上自洽的时变无线信道数据；
- 能复现两个传统预测 baseline 和一个小 GRU；
- 明确实现和分析自己的 motion-conditioned 方法；
- 有充分的速度、预测时距、噪声、跨场景实验；
- 代码可复现，能解释成功与失败的场景。

---

## 11. 学生需要学的知识（按优先级）

### 第一阶段：够用即可，不要求全面掌握通信原理

**Python：** NumPy、Matplotlib、Pandas、类和模块、文件读写、Git。  
**PyTorch：** Dataset/DataLoader、Linear、GRU、优化器、训练/验证曲线、模型保存与加载。  
**通信基础：** 复数信道系数、SNR、多径、Doppler、OFDM 基础、CSI、beamforming、NMSE。  
**数学基础：** 矩阵运算、最小二乘、时间序列、自相关、简单的模型评估。

### 第二阶段：做论文时再补

Sionna CDL、CIR→OFDM 信道响应、channel aging、AR 预测、MRT 与 Shannon-rate 指标、机器学习泛化与数据泄漏。

### 暂时不需要

大型 Transformer、Diffusion、GNN、端到端 MU-MIMO feedback、强化学习、复杂 LMMSE 检测器、工业机器人运动控制器、FPGA 实现。

---

## 12. 给学生的第一周任务（可直接布置）

1. 在游戏本上配置 Python、PyTorch、Sionna，运行官方 **MIMO OFDM over CDL** 教程的最小例子。
2. 用 Sionna 生成一条连续 64 个采样点的时变 CSI，保存数据并画出幅度、实部、虚部随时间曲线。
3. 用不同 speed 设置对比信道时间自相关衰减。
4. 写一个 `Last CSI` 预测器，画出 horizon=1/2/4 下的 NMSE。
5. 提交 README：使用了什么模型、张量形状是什么、什么地方还没理解、复现运行命令。

**第一周成功标准：** 不需要训练神经网络，但必须证明生成的序列是连续、可复现且随速度统计变化合理的。若学生能独立完成这些任务，后续训练 GRU 基本不会成为主要瓶颈。

---

## 13. 真实风险与备选路径

| 风险 | 后果 | 处理方式 |
|---|---|---|
| 运动信息与 channel realization 没有严格关联 | 创新主张失效 | 只保留确实影响 Doppler 的 speed；必要时做 RT/几何一致数据 |
| 所有样本过于慢衰落 | Last CSI 已经很强 | 调整有物理依据的预测时距和速度范围，而非人为破坏相关性 |
| 很多跨轨迹数据泄漏 | 实验性能虚高 | 按 trajectory ID 划分并固定随机种子 |
| Motion-GRU 不优于参数匹配 GRU | 论文主要创新不成立 | 先做统计分析；改用明晰的 robust/low-complexity 研究问题，不虚构增益 |
| 仅在 CDL-C 上有效 | 泛化存疑 | 至少跨一个 CDL profile；清楚说明 domain shift |
| Sionna RT 计算压力大 | 错过投稿 | RT 列为毕设后半年的扩展，不进入 VTC 最小闭环 |
| 工程太大 | 学生陷入调试 | 新仓库只维护一个时序预测任务，不移植整个大模型 |
| 两个月科研结果不足 | 无法形成合格 regular paper | 按时完成可靠 baseline 和毕设基础，不为投稿牺牲科研正确性 |

## 14. 导师和学生的分工

**学生负责：** Sionna 环境、时序数据管线、轻量基线和模型、主实验、测试、图表与论文初稿。  
**导师负责：** 确认物理模型有效性、给出可复用代码和参数约定、审查 baseline 公平性、确定是否具备投稿创新、指导结果分析与写作。  
**共同决策：** 12 月底做第一次 Go/No-Go：只有在运动辅助带来可信、可重复、能传递到通信性能的增益时，才将 VTC regular paper 作为主攻；否则继续发展硕士毕设，不强行投稿。

---

## 15. 官方资料与选读论文

### 官方资料

1. IEEE VTC2027-Fall Call for Papers：<https://events.vtsociety.org/vtc2027-fall/call-for-papers/>
2. Sionna PHY Channel Models：<https://nvlabs.github.io/sionna/phy/api/channel/channel.html>
3. Sionna MIMO-OFDM over CDL tutorial：<https://nvlabs.github.io/sionna/v2.1.0/phy/tutorials/notebooks/MIMO_OFDM_Transmissions_over_CDL.html>
4. Sionna RT Mobility tutorial（可选进阶）：<https://nvlabs.github.io/sionna/rt/tutorials/Mobility.html>

### 相关研究（开始前认真读摘要、模型与比较基线）

1. *A Frequency Domain Predictive Channel Model for 6G Wireless MIMO Communications Based on Deep Learning*, IEEE TCOM, 2024：<https://doi.org/10.1109/TCOMM.2024.3376602>。
2. *Channel Tracking with Minimal Overhead for Wideband MIMO Mobile Communication Systems*, VTC2024-Spring：<https://ieeevtc.org/vtc2024spring/DATA/PID2024002451.pdf>。
3. *Predicted Position-Driven Deep Learning Channel Estimation for Massive MIMO Systems*, Digital Signal Processing, 2024：<https://www.sciencedirect.com/science/article/pii/S1051200424001921>。
4. *Continuous-Time Transformer-Based Channel Prediction With Non-Uniform Pilot Pattern*, TWC 2026（检查任务与场景差异）：<https://eprints.soton.ac.uk/510410/2/TWC2026-Feb.pdf>。

> **最后的选题建议：** 对游戏本和初学者最稳妥的第一版，是 **“8天线单用户 MISO-OFDM + Sionna 时变 CDL + speed-aware residual GRU + MRT 速率评估”**。不引入重型 Transformer；不同时做导频估计、反馈压缩和 MU-MIMO。先证明一个小但物理正确、统计可信的结论，再扩展成完整硕士毕设。
