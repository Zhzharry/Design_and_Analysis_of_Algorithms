"""部署收益对比图：文件 / 内存 / 推理（相对 Baseline）。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.visualization.plots import _figsize_for_amounts, _style_amount_axis

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_BASE = "#1f77b4"
COLOR_DENSE = "#d62728"
COLOR_SPARSE = "#2ca02c"


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_deployment_benefits(
    rows: list[dict],
    baseline_file_kb: float,
    baseline_mem_kb: float,
) -> list[Path]:
    out = config.FIGURE_DEPLOYMENT_DIR
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    amounts = np.array([r["amount"] * 100 for r in rows])
    n = len(amounts)
    fw = _figsize_for_amounts(n)

    # 1. 文件体积对比（折线，避免 19 档柱状拥挤）
    fig, ax = plt.subplots(figsize=fw)
    ax.axhline(baseline_file_kb, color=COLOR_BASE, ls="--", lw=2, label=f"Baseline 稠密 ({baseline_file_kb:.1f} KB)")
    ax.plot(amounts, [r["file_dense_kb"] for r in rows], "o-", color=COLOR_DENSE, ms=4, label="剪枝后-稠密存盘")
    ax.plot(amounts, [r["file_sparse_kb"] for r in rows], "s-", color=COLOR_SPARSE, ms=4, label="剪枝后-稀疏存盘")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("文件大小 (KB)")
    ax.set_title("部署收益1：模型文件体积（相对 Baseline 虚线）")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "deployment_file_size.png"))

    # 2. 文件压缩比
    fig, ax = plt.subplots(figsize=fw)
    ratio = [r["file_sparse_vs_baseline_ratio"] for r in rows]
    ax.plot(amounts, ratio, "o-", color=COLOR_SPARSE, ms=4, label="稀疏/Baseline")
    ax.axhline(1.0, color=COLOR_BASE, ls=":", label="Baseline=1.0")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("文件大小比例 (越小越好)")
    ax.set_title("部署收益1：稀疏存储相对 Baseline 体积比")
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "deployment_file_ratio.png"))

    # 3. 内存估算
    fig, ax = plt.subplots(figsize=fw)
    ax.axhline(baseline_mem_kb, color=COLOR_BASE, ls="--", lw=2, label=f"Baseline 权重内存 ({baseline_mem_kb:.1f} KB)")
    ax.plot(amounts, [r["mem_dense_kb"] for r in rows], "o-", color=COLOR_DENSE, ms=4, label="剪枝-稠密加载")
    ax.plot(amounts, [r["mem_sparse_est_kb"] for r in rows], "s-", color=COLOR_SPARSE, ms=4, label="剪枝-稀疏加载估算")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("权重内存估算 (KB)")
    ax.set_title("部署收益2：权重驻留内存（相对 Baseline）")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    paths.append(_save(fig, out / "deployment_memory.png"))

    # 4. 内存节省比例
    fig, ax = plt.subplots(figsize=fw)
    mem_ratio = [r["mem_sparse_vs_baseline_ratio"] for r in rows]
    ax.plot(amounts, mem_ratio, "s-", color=COLOR_SPARSE, ms=4)
    ax.axhline(1.0, color=COLOR_BASE, ls=":")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("稀疏内存 / Baseline 稠密内存")
    ax.set_title("部署收益2：稀疏驻留内存相对 Baseline 比例")
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "deployment_memory_ratio.png"))

    # 5. 完整模型推理耗时（说明非结构化默认不快）
    fig, ax = plt.subplots(figsize=fw)
    base_t = rows[0]["infer_baseline_sec"] if rows else 1.0
    ax.axhline(base_t, color=COLOR_BASE, ls="--", lw=2, label=f"Baseline ({base_t:.3f}s/30轮)")
    ax.plot(amounts, [r["infer_pruned_dense_sec"] for r in rows], "o-", color=COLOR_DENSE, ms=4, label="剪枝后-稠密推理")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("前向耗时 (秒)")
    ax.set_title("部署收益3a：完整模型推理（PyTorch 稠密，往往接近 Baseline）")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "deployment_infer_dense.png"))

    # 6. FC 稀疏乘加速比
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, [r["fc1_speedup"] for r in rows], "o-", label="fc1 稀疏/稠密", ms=4)
    ax.plot(amounts, [r["fc2_speedup"] for r in rows], "s-", label="fc2 稀疏/稠密", ms=4)
    ax.plot(amounts, [r["fc_avg_speedup"] for r in rows], "D-", color="#9467bd", label="FC 平均加速比", ms=4)
    ax.axhline(1.0, color="black", lw=0.8, label="无加速线")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("加速比 (>1 表示稀疏乘更快)")
    ax.set_title("部署收益3b：全连接层稀疏矩阵乘 vs 稠密（剪枝的好处）")
    _style_amount_axis(ax, amounts)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "deployment_fc_speedup.png"))

    # 7. 理论 FLOPs 比例
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, [r["flops_ratio_vs_baseline"] * 100 for r in rows], "^-", color="#17becf", ms=4)
    ax.axhline(100, color=COLOR_BASE, ls=":", label="Baseline 100%")
    ax.set_xlabel("剪枝比例 (%)")
    ax.set_ylabel("相对 Baseline 有效 MAC (%)")
    ax.set_title("部署收益3c：理论计算量随稀疏度下降")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "deployment_flops.png"))

    # 8. 综合仪表盘
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax in axes.flat:
        _style_amount_axis(ax, amounts)
    axes[0, 0].plot(amounts, ratio, "-", color=COLOR_SPARSE, ms=3)
    axes[0, 0].axhline(1, color=COLOR_BASE, ls="--")
    axes[0, 0].set_title("文件：稀疏/Baseline")

    axes[0, 1].plot(amounts, mem_ratio, "-", color=COLOR_SPARSE, ms=3)
    axes[0, 1].axhline(1, color=COLOR_BASE, ls="--")
    axes[0, 1].set_title("内存：稀疏/Baseline")

    axes[1, 0].plot(amounts, [r["fc_avg_speedup"] for r in rows], "o-", color="#9467bd", ms=3)
    axes[1, 0].axhline(1, color="black", lw=0.8)
    axes[1, 0].set_title("FC 稀疏加速比")

    axes[1, 1].plot(amounts, [r["flops_ratio_vs_baseline"] * 100 for r in rows], "s-", color="#17becf", ms=3)
    axes[1, 1].axhline(100, color=COLOR_BASE, ls="--")
    axes[1, 1].set_title("理论 MAC %")

    fig.suptitle("剪枝部署收益综合仪表盘（均相对 Baseline）", fontsize=13, y=1.01)
    paths.append(_save(fig, out / "deployment_dashboard.png"))

    return paths
