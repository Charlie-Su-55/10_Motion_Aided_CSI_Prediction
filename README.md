# Motion-Aided Lightweight Channel Prediction for Mobile Industrial Devices

独立科研仓库（MSc Thesis & IEEE VTC2027-Fall 冲刺项目），全部环境、代码、预生成信道数据、模型权重与论文均集中存放于 `G:\`。

## 目录结构

```text
G:\
├── env\                                    # 绿色工具与缓存目录（Git、uv、Python、PyTorch/Matplotlib 缓存，不占 C 盘）
│   ├── Git\                                # 官方 MinGit 2.56.1
│   ├── uv\                                 # uv 缓存与托管 Python 3.11
│   ├── cache\                              # torch / pip / matplotlib / hf 缓存
│   └── activate.ps1                        # 一键激活 PowerShell 环境脚本
└── 10_Motion_Aided_CSI_Prediction\         # 本 Git 仓库
    ├── .venv\                              # Python 3.11 + PyTorch CUDA + Sionna 2.x PHY 虚拟环境
    ├── ccfa.yaml                           # CCFA-Skills 项目状态跟踪文件
    ├── pyproject.toml                      # 项目元数据与依赖定义
    ├── configs/                            # 信道、训练、评估 YAML 配置
    ├── scripts/                            # CLI 入口脚本（00_check_env.py 起步）
    ├── src/motion_csi/                     # 核心模块（channel / data / models / training / evaluation）
    ├── tests/                              # pytest 单元测试与防泄漏检查
    ├── data/                               # 离线预生成 Sionna CDL 数据集（.gitignore）
    ├── runs/                               # 模型 checkpoints 与 TensorBoard 日志（.gitignore）
    ├── results/                            # 评估 CSV 与论文图表
    ├── paper/                              # IEEE VTC2027-Fall LaTeX 论文目录（IEEEtran.cls + main.tex）
    ├── docs/                               # 研究计划与数据规范文档
    ├── reviews/                            # CCFA 审稿与修订台账
    └── submission/                         # 投稿前核查记录
```

## 快速启动

在 PowerShell 或 VS Code 终端中激活环境：

```powershell
. G:\env\activate.ps1
cd G:\10_Motion_Aided_CSI_Prediction
```

验证本机 GPU、PyTorch 与 Sionna 2.x 时变 CDL 链路：

```powershell
python scripts/00_check_env.py
pytest
```

## 规划 CLI 契约

- `python scripts/00_check_env.py` — 检查 GPU/CUDA/PyTorch/Sionna 2.x 并记录环境元数据（已实现）
- `python scripts/01_generate_cdl_sequences.py --config configs/channel_cdl_small.yaml --split all` — 离线生成 CDL 时变序列（待 Week 1 实现）
- `python scripts/02_validate_sequences.py --data data/cdl_small` — 验证时间自相关与速度统计差异（待 Week 1 实现）
- `python scripts/03_make_splits.py --data data/cdl_small --seed 42` — 按完整 trajectory ID 划分训练/验证/测试集（待 Week 2 实现）
- `python scripts/04_train.py --config configs/train_gru.yaml --model csi_gru --seed 42` — 训练基线与提案模型（待 Week 3–4 实现）
- `python scripts/05_evaluate.py --run-dir runs/motion_gru_seed42` — 评估 NMSE 与 MRT 波束成形速率（待 Week 2–5 实现）
- `python scripts/06_make_figures.py --metrics results/metrics.csv` — 生成论文图表（待 Week 5–6 实现）
