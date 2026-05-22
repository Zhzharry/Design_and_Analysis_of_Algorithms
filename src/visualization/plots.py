from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src import config

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_OFFICIAL = "#d62728"
COLOR_CUSTOM = "#ff7f0e"
COLOR_BASELINE = "#1f77b4"
COLOR_AGREE = "#2ca02c"


def _style_amount_axis(ax, amounts: np.ndarray, *, many_threshold: int = 10) -> None:
    """剪枝档位较多时旋转刻度，避免重叠。"""
    if len(amounts) > many_threshold:
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.set_xticks(amounts)


def _figsize_for_amounts(n: int, base_w: float = 10) -> tuple[float, float]:
    return (max(base_w, n * 0.45), 5.5)


def plot_baseline_curve(
    train_accs: list[float],
    test_accs: list[float],
    save_path: Path | None = None,
) -> Path:
    config.FIGURE_BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    path = save_path or (config.FIGURE_BASELINE_DIR / "baseline_training_curve.png")
    epochs = range(1, len(train_accs) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, "o-", label="训练集准确率")
    ax.plot(epochs, test_accs, "s-", label="测试集准确率")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("准确率 (%)")
    ax.set_title("Baseline 训练曲线 (MNIST / LeNet)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pruning_results(
    rows: list[dict],
    baseline_acc: float,
    save_dir: Path | None = None,
) -> tuple[Path, Path]:
    out = save_dir or config.FIGURE_PRUNING_DIR
    out.mkdir(parents=True, exist_ok=True)
    amounts = [r["amount"] * 100 for r in rows]
    acc_prune = [r["acc_after_prune"] for r in rows]
    acc_ft = [r["acc_after_finetune"] for r in rows]
    sparsity = [r["global_sparsity"] for r in rows]

    p1 = out / "pruning_vs_accuracy.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(amounts, acc_prune, "o-", color="#d62728", label="剪枝后（未微调）")
    ax.plot(amounts, acc_ft, "s-", color="#2ca02c", label="剪枝 + 微调后")
    ax.axhline(baseline_acc, color=COLOR_BASELINE, linestyle="--", label=f"Baseline ({baseline_acc:.2f}%)")
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_title("L1 非结构化剪枝：准确率对比")
    ax.set_xticks(amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    p2 = out / "sparsity_vs_accuracy.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sparsity, acc_prune, "o-", color="#d62728", label="剪枝后（未微调）")
    ax.plot(sparsity, acc_ft, "s-", color="#2ca02c", label="剪枝 + 微调后")
    ax.axhline(baseline_acc, color=COLOR_BASELINE, linestyle="--", label=f"Baseline ({baseline_acc:.2f}%)")
    ax.set_xlabel("全局稀疏度 (%)")
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_title("全局稀疏度 vs 测试准确率")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    return p1, p2


def _rows_by_method(rows: list[dict], method: str) -> list[dict]:
    return sorted(
        [r for r in rows if r["method"] == method],
        key=lambda x: x["amount"],
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_comparison_results(
    rows: list[dict],
    baseline_acc: float,
    save_dir: Path | None = None,
) -> list[Path]:
    """多角度对比官方 / 自研 / Baseline，返回全部图表路径。"""
    out = save_dir or config.FIGURE_PRUNING_DIR
    out.mkdir(parents=True, exist_ok=True)
    off = _rows_by_method(rows, "official")
    cus = _rows_by_method(rows, "custom")
    amounts = np.array([r["amount"] * 100 for r in off])
    n = len(amounts)
    x = np.arange(n)
    width = 0.35
    paths: list[Path] = []

    def _series(data: list[dict], key: str) -> np.ndarray:
        return np.array([r[key] for r in data])

    off_prune = _series(off, "acc_after_prune")
    off_ft = _series(off, "acc_after_finetune")
    cus_prune = _series(cus, "acc_after_prune")
    cus_ft = _series(cus, "acc_after_finetune")
    off_drop = _series(off, "drop_vs_baseline")
    cus_drop = _series(cus, "drop_vs_baseline")
    off_recover = off_ft - off_prune
    cus_recover = cus_ft - cus_prune
    gap_ft = cus_ft - off_ft
    gap_prune = cus_prune - off_prune
    sparsity = _series(off, "global_sparsity")
    agree = _series(off, "mask_agreement_pct") if off[0].get("mask_agreement_pct") is not None else None

    fw = _figsize_for_amounts(n)

    # ---- 1. 总览：剪枝比例 vs 准确率（四曲线 + baseline）----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, off_prune, "o--", color=COLOR_OFFICIAL, label="官方-剪枝后", ms=4)
    ax.plot(amounts, off_ft, "s-", color=COLOR_OFFICIAL, label="官方-微调后", ms=4)
    ax.plot(amounts, cus_prune, "o--", color=COLOR_CUSTOM, label="自研-剪枝后", ms=4)
    ax.plot(amounts, cus_ft, "s-", color=COLOR_CUSTOM, label="自研-微调后", ms=4)
    ax.axhline(baseline_acc, color=COLOR_BASELINE, linestyle=":", lw=2, label=f"Baseline ({baseline_acc:.2f}%)")
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_title("视角1：剪枝比例 → 测试准确率")
    _style_amount_axis(ax, amounts)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_pruning_vs_accuracy.png"))

    # ---- 2. 稀疏度 vs 准确率（双方法）----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(sparsity, off_prune, "o--", color=COLOR_OFFICIAL, label="官方-剪枝后")
    ax.plot(sparsity, off_ft, "s-", color=COLOR_OFFICIAL, label="官方-微调后")
    ax.plot(sparsity, cus_prune, "o--", color=COLOR_CUSTOM, label="自研-剪枝后")
    ax.plot(sparsity, cus_ft, "s-", color=COLOR_CUSTOM, label="自研-微调后")
    ax.axhline(baseline_acc, color=COLOR_BASELINE, linestyle=":", label=f"Baseline ({baseline_acc:.2f}%)")
    ax.set_xlabel("全局稀疏度 (%)")
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_title("视角2：全局稀疏度 → 测试准确率")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_sparsity_vs_accuracy.png"))

    # ---- 3. 微调恢复量（finetune - prune）----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, off_recover, "s-", color=COLOR_OFFICIAL, label="官方恢复量", ms=4)
    ax.plot(amounts, cus_recover, "s-", color=COLOR_CUSTOM, label="自研恢复量", ms=4)
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("准确率提升 (微调后 - 剪枝后) %")
    ax.set_title("视角3：微调挽救效果（恢复量）")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_recovery_rate.png"))

    # ---- 4. 相对 Baseline 下降 ----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, off_drop, "o-", color=COLOR_OFFICIAL, label="官方-微调后下降", ms=4)
    ax.plot(amounts, cus_drop, "s-", color=COLOR_CUSTOM, label="自研-微调后下降", ms=4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("相对 Baseline 下降 (%)")
    ax.set_title("视角4：相对 Baseline 的精度损失")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_drop_vs_baseline.png"))

    # ---- 5. 双阶段差值折线（自研 − 官方）----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, gap_prune, "o-", color="#8c564b", label="剪枝后差值", ms=4)
    ax.plot(amounts, gap_ft, "s-", color="#9467bd", label="微调后差值", ms=4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("准确率差值 (自研 - 官方) %")
    ax.set_title("视角5：两方法准确率差异（全阶段）")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_accuracy_gap_lines.png"))

    # ---- 6. 微调后差值（折线，档位多时用折线更清晰）----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, gap_ft, "-", color="#9467bd", label="微调后差值", ms=4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("准确率差值 (自研 - 官方) %")
    ax.set_title("视角6：微调后准确率差异")
    _style_amount_axis(ax, amounts)
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_accuracy_gap.png"))

    # ---- 7. 四曲线准确率（替代拥挤分组柱状）----
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, off_prune, "o--", color=COLOR_OFFICIAL, alpha=0.7, label="官方-剪枝后", ms=3)
    ax.plot(amounts, off_ft, "-", color=COLOR_OFFICIAL, label="官方-微调后", ms=3)
    ax.plot(amounts, cus_prune, "s--", color=COLOR_CUSTOM, alpha=0.7, label="自研-剪枝后", ms=3)
    ax.plot(amounts, cus_ft, "-", color=COLOR_CUSTOM, label="自研-微调后", ms=3)
    ax.axhline(baseline_acc, color=COLOR_BASELINE, linestyle="--", label="Baseline")
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_title("视角7：官方/自研 剪枝后 vs 微调后")
    _style_amount_axis(ax, amounts)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_grouped_bars.png"))

    # ---- 8. 推理耗时对比 ----
    off_time = _series(off, "infer_time_sec")
    cus_time = _series(cus, "infer_time_sec")
    fig, ax = plt.subplots(figsize=fw)
    ax.plot(amounts, off_time, "o-", color=COLOR_OFFICIAL, label="官方", ms=4)
    ax.plot(amounts, cus_time, "s-", color=COLOR_CUSTOM, label="自研", ms=4)
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("测试集推理耗时 (秒)")
    ax.set_title("视角8：剪枝后推理耗时对比")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_infer_time.png"))

    # ---- 9. mask 一致率 ----
    if agree is not None:
        fig, ax = plt.subplots(figsize=fw)
        ax.plot(amounts, agree, "D-", color=COLOR_AGREE, ms=4)
        ax.set_ylim(0, 100.5)
        ax.set_xlabel("剪枝比例 amount (%)")
        ax.set_ylabel("mask 一致率 (%)")
        ax.set_title("视角9：剪枝掩码一致率（算法等价性）")
        _style_amount_axis(ax, amounts)
        ax.grid(True, alpha=0.3)
        paths.append(_save(fig, out / "comparison_mask_agreement.png"))

    # ---- 10. 并排子图：官方 | 自研 镜像 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, prune, ft, title, color in [
        (axes[0], off_prune, off_ft, "官方 PyTorch", COLOR_OFFICIAL),
        (axes[1], cus_prune, cus_ft, "自研仿真", COLOR_CUSTOM),
    ]:
        ax.plot(amounts, prune, "o--", color=color, label="剪枝后")
        ax.plot(amounts, ft, "s-", color=color, label="微调后")
        ax.axhline(baseline_acc, color=COLOR_BASELINE, linestyle=":", label="Baseline")
        ax.set_title(title)
        ax.set_xlabel("剪枝比例 (%)")
        _style_amount_axis(ax, amounts)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("测试集准确率 (%)")
    fig.suptitle("视角10：官方 vs 自研 并排对比", fontsize=12, y=1.02)
    paths.append(_save(fig, out / "comparison_side_by_side.png"))

    # ---- 11. 热力图：各 amount 下关键指标差值 ----
    metrics = np.array(
        [
            gap_prune,
            gap_ft,
            cus_recover - off_recover,
            cus_time - off_time,
        ]
    )
    metric_labels = [
        "准确率差\n(剪枝后)",
        "准确率差\n(微调后)",
        "恢复量差\n(自研-官方)",
        "推理耗时差\n(秒)",
    ]
    fig, ax = plt.subplots(figsize=(max(12, n * 0.5), 4))
    im = ax.imshow(metrics, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"{a:.0f}%" for a in amounts], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(metric_labels)))
    ax.set_yticklabels(metric_labels)
    ax.set_xlabel("剪枝比例 amount")
    ax.set_title("视角11：多指标差值热力图 (自研 - 官方)")
    if n <= 12:
        for i in range(metrics.shape[0]):
            for j in range(metrics.shape[1]):
                ax.text(j, i, f"{metrics[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="差值")
    paths.append(_save(fig, out / "comparison_heatmap_gap.png"))

    # ---- 12. 综合仪表盘 2×2 ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax in axes.flat:
        _style_amount_axis(ax, amounts)
    axes[0, 0].plot(amounts, off_ft, "o-", color=COLOR_OFFICIAL, label="官方", ms=3)
    axes[0, 0].plot(amounts, cus_ft, "s-", color=COLOR_CUSTOM, label="自研", ms=3)
    axes[0, 0].axhline(baseline_acc, color=COLOR_BASELINE, ls=":", label="Baseline")
    axes[0, 0].set_title("微调后准确率")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(amounts, gap_ft, "-", color="#9467bd", label="微调后差")
    axes[0, 1].plot(amounts, gap_prune, "--", color="#8c564b", label="剪枝后差")
    axes[0, 1].axhline(0, color="black", lw=0.8)
    axes[0, 1].set_title("自研 - 官方 差值")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(amounts, off_recover, "o-", color=COLOR_OFFICIAL, label="官方", ms=3)
    axes[1, 0].plot(amounts, cus_recover, "s-", color=COLOR_CUSTOM, label="自研", ms=3)
    axes[1, 0].set_title("微调恢复量")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    if agree is not None:
        axes[1, 1].plot(amounts, agree, "D-", color=COLOR_AGREE, ms=3)
        axes[1, 1].set_ylim(0, 100.5)
        axes[1, 1].set_title("mask 一致率 (%)")
    else:
        axes[1, 1].text(0.5, 0.5, "无 mask 数据", ha="center", va="center", transform=axes[1, 1].transAxes)
    axes[1, 1].grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("剪枝比例 (%)")
    fig.suptitle("视角12：综合仪表盘", fontsize=13, y=1.01)
    paths.append(_save(fig, out / "comparison_dashboard.png"))

    # ---- 13. 仅「剪枝后」损伤对比（突出瞬时掉点）----
    fig, ax = plt.subplots(figsize=fw)
    damage_off = baseline_acc - off_prune
    damage_cus = baseline_acc - cus_prune
    ax.plot(amounts, damage_off, "o-", color=COLOR_OFFICIAL, label="官方", ms=4)
    ax.plot(amounts, damage_cus, "s-", color=COLOR_CUSTOM, label="自研", ms=4)
    ax.set_xlabel("剪枝比例 amount (%)")
    ax.set_ylabel("相对 Baseline 掉点 (%)")
    ax.set_title("视角13：剪枝直测瞬时损伤（未微调）")
    _style_amount_axis(ax, amounts)
    ax.legend()
    ax.grid(True, alpha=0.3)
    paths.append(_save(fig, out / "comparison_prune_damage.png"))

    return paths
