# MNIST 神经网络 L1 非结构化剪枝实验

基于 `todolist.md` 实现的完整实验工程，使用 Anaconda 环境 **`exp_1`** 运行。

## 项目结构（一眼看懂职责）

```
实验汇报/
├── README.md                 ← 你正在看的：怎么跑、目录说明
├── environment.yml           ← conda 环境 exp_1 定义
├── reason/                   ← 算法原理、实现细节、结论依据（写报告用）
│   └── L1非结构化剪枝-原理与实现.md
├── todolist.md               ← 实验设计与报告要点（清单）
│
├── scripts/                  ← 【入口】只从这里运行，按编号顺序
│   ├── 01_train_baseline.py       阶段一：训练并保存 Baseline
│   ├── 02_run_pruning_experiment.py  阶段二：官方 vs 自研对比 + 出图
│   ├── 03_analyze_deployment_benefits.py  阶段三：文件/内存/推理收益仿真
│   └── run_all.py                 一键跑完 01 + 02 + 03
│
├── src/                      ← 【核心代码库】被 scripts 调用，不直接双击运行
│   ├── config.py                路径、超参（改实验只改这里）
│   ├── models/lenet.py          LeNet 网络 + 剪枝目标层
│   ├── data/mnist.py            MNIST 下载与 DataLoader
│   ├── training/engine.py       训练一轮 / 测试评估
│   ├── pruning/
│   │   ├── l1_core.py           自研：L1 mask 计算（核心数学）
│   │   ├── official.py          官方：prune.l1_unstructured
│   │   ├── custom.py            自研：掩码仿真 + 梯度屏蔽
│   │   ├── analysis.py          官方 vs 自研对比分析
│   │   └── metrics.py           稀疏度统计
│   ├── visualization/plots.py     折线图绘制
│   └── utils/                   随机种子、保存加载权重
│
├── data/                     ← 【原始数据】torchvision 自动下载 MNIST
│   └── mnist/
│
└── outputs/                  ← 【实验产出】跑完后在这里找结果
    ├── checkpoints/baseline_model.pth
    ├── tables/
    │   ├── results_pruning_comparison.csv   官方+自研对比
    │   ├── mask_agreement_official_vs_custom.csv
    │   └── pruning_comparison_report.md
    ├── figures/                    # 图表按阶段分子目录，避免杂乱
    │   ├── 01_baseline/            # 阶段一：Baseline 训练曲线
    │   ├── 02_pruning_comparison/  # 阶段二：准确率/官方自研对比（约 13 张）
    │   └── 03_deployment_benefits/ # 阶段三：文件/内存/推理收益（8 张）
    └── logs/                  （预留，可扩展训练日志）
```

| 目录/文件 | 作用 |
|-----------|------|
| `scripts/` | 实验**入口**，对应 todolist 阶段一、二 |
| `src/` | 可复用模块，逻辑集中、便于写报告引用 |
| `data/` | 数据集缓存，与代码和结果分离 |
| `outputs/` | 所有**生成物**（模型、表格、图），不污染源码 |

## 环境准备

本机若没有 `exp_1`，可用仓库中的 `environment.yml` 创建：

```bash
cd "e:\我的文档\大三下\算法\实验汇报"
conda env create -f environment.yml
conda activate exp_1
```

若你已有同名环境，只需激活：

```bash
conda activate exp_1
```

## 运行方式

在**项目根目录**执行（保证 `import src` 正确）：

```bash
# 阶段一：训练 Baseline（约 1~3 分钟，CPU）
python scripts/01_train_baseline.py

# 阶段二：剪枝仿真实验（每 5% 一档：5%~95%，含微调；耗时较长）
python scripts/02_run_pruning_experiment.py

# 若旧图散落在 figures 根目录，可整理到子文件夹
python scripts/organize_figures.py

# 阶段三：部署收益（文件体积、内存、FC稀疏加速）— 需先完成阶段一
python scripts/03_analyze_deployment_benefits.py

# 或一键全流程
python scripts/run_all.py
```

## 实验配置

默认超参见 `src/config.py`：

- 随机种子 `42`，Batch `64`，Adam `lr=1e-3`，Baseline 训练 `5` epoch
- 剪枝比例：**每 5% 一档** `5% ~ 95%`（共 19 组，见 `config.PRUNE_AMOUNTS`）
- 微调：`1` epoch，`lr=1e-4`
- 进度条：默认开启（`src/config.py` 中 `SHOW_PROGRESS = True`，依赖 `tqdm`）

## 产出说明

| 产出 | 含义 |
|------|------|
| `outputs/checkpoints/baseline_model.pth` | **Baseline**（未剪枝） |
| `outputs/tables/results_pruning_comparison.csv` | 官方 + 自研 五组对比数据 |
| `outputs/tables/pruning_comparison_report.md` | 自动生成的文字分析 |
| `outputs/figures/02_pruning_comparison/` | 剪枝准确率与官方/自研对比图 |
| `outputs/figures/03_deployment_benefits/` | 文件体积、内存、推理收益图 |

**阶段二图表目录** `outputs/figures/02_pruning_comparison/`：

| 文件 | 视角 |
|------|------|
| `comparison_pruning_vs_accuracy.png` | 剪枝比例 → 准确率 |
| `comparison_sparsity_vs_accuracy.png` | 稀疏度 → 准确率 |
| `comparison_recovery_rate.png` | 微调恢复量 |
| `comparison_drop_vs_baseline.png` | 相对 Baseline 损失 |
| `comparison_prune_damage.png` | 剪枝直测瞬时掉点 |
| `comparison_accuracy_gap.png` / `_lines.png` | 自研−官方 差值 |
| `comparison_grouped_bars.png` | 分组柱状 |
| `comparison_infer_time.png` | 推理耗时 |
| `comparison_mask_agreement.png` | 掩码一致率 |
| `comparison_side_by_side.png` | 官方/自研并排 |
| `comparison_heatmap_gap.png` | 多指标差值热力图 |
| `comparison_dashboard.png` | 2×2 综合仪表盘 |

**阶段一** `outputs/figures/01_baseline/`：`baseline_training_curve.png`

**阶段三** `outputs/figures/03_deployment_benefits/`：

| 文件 | 视角 |
|------|------|
| `deployment_file_size.png` | 文件体积：Baseline vs 稠密存盘 vs 稀疏存盘 |
| `deployment_file_ratio.png` | 稀疏文件 / Baseline 比例 |
| `deployment_memory.png` | 权重内存估算对比 |
| `deployment_memory_ratio.png` | 稀疏内存 / Baseline |
| `deployment_infer_dense.png` | 完整模型稠密推理耗时 |
| `deployment_fc_speedup.png` | FC 层稀疏乘加速比 |
| `deployment_flops.png` | 理论 MAC 相对 Baseline |
| `deployment_dashboard.png` | 四项收益综合仪表盘 |

## 三种对比对象

| 对象 | 实现位置 | 说明 |
|------|----------|------|
| **Baseline** | `01_train_baseline.py` | 不剪枝，作为准确率参照线 |
| **official** | `src/pruning/official.py` | `torch.nn.utils.prune.l1_unstructured` |
| **custom** | `src/pruning/custom.py` + `l1_core.py` | 自研：按 $\|w\|$ 淘汰最小 `amount` 比例，掩码仿真 |

阶段二对每组 `amount` 各跑 **official** 与 **custom** 两条流水线，并检验二者 **mask 一致率**。

## 算法说明（报告可照抄结构）

- **原理**：$L_1$ 非结构化幅度剪枝，按 $|w|$ 从小到大剪掉 `amount` 比例的连接
- **对象**：`conv1/conv2/fc1/fc2` 的 `weight`
- **流程**：每次从同一 baseline 重启 → 剪枝（官方或自研）→ 测准确率 → 微调 → 再测 → 对比记录
