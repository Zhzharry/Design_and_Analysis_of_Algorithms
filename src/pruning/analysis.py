"""官方 vs 自研剪枝的掩码一致性及实验结果对比分析。"""
from __future__ import annotations

from pathlib import Path

import torch

from src import config
from src.models.lenet import LeNetMNIST
from src.pruning.custom import apply_custom_l1_pruning, extract_custom_masks
from src.pruning.official import apply_official_l1_pruning, extract_official_masks
from src.utils.io import load_baseline_weights


def compare_masks_on_baseline(
    amount: float,
    device: torch.device | None = None,
) -> dict:
    """
    在同一 baseline 权重上分别施加官方/自研剪枝，对比 mask 是否一致。
    不跑训练，仅验证算法实现等价性。
    """
    device = device or torch.device("cpu")
    base = LeNetMNIST().to(device)
    load_baseline_weights(base)

    official = LeNetMNIST().to(device)
    load_baseline_weights(official)
    apply_official_l1_pruning(official, amount)
    masks_off = extract_official_masks(official)

    custom = LeNetMNIST().to(device)
    load_baseline_weights(custom)
    apply_custom_l1_pruning(custom, amount)
    masks_cus = extract_custom_masks(custom)

    layer_report = {}
    total_match = total_elems = 0
    for layer_name in ("conv1", "conv2", "fc1", "fc2"):
        if layer_name not in masks_off or layer_name not in masks_cus:
            continue
        m_off = masks_off[layer_name].bool().cpu()
        m_cus = masks_cus[layer_name].bool().cpu()
        match = (m_off == m_cus).sum().item()
        n = m_off.numel()
        layer_report[layer_name] = {
            "match": match,
            "total": n,
            "agreement_pct": 100.0 * match / n,
        }
        total_match += match
        total_elems += n

    return {
        "amount": amount,
        "layers": layer_report,
        "global_agreement_pct": 100.0 * total_match / total_elems if total_elems else 0.0,
    }


def build_experiment_summary(
    rows: list[dict],
    baseline_acc: float,
    mask_reports: list[dict],
) -> str:
    """根据 CSV 行数据生成 Markdown 对比分析。"""
    lines = [
        "# 剪枝方法对比分析报告",
        "",
        "## 实验设置",
        "",
        "- **Baseline**：未剪枝基准模型",
        "- **official**：`torch.nn.utils.prune.l1_unstructured`（PyTorch 官方）",
        "- **custom**：自研实现，按 $|w|$ 取最小 `amount` 比例置零（`src/pruning/l1_core.py` + 掩码仿真）",
        "",
        f"- Baseline 测试准确率: **{baseline_acc:.2f}%**",
        "",
        "## 掩码一致性（官方 vs 自研，剪枝后未训练）",
        "",
        "| amount | 全局 mask 一致率 |",
        "|--------|------------------|",
    ]
    for r in mask_reports:
        lines.append(
            f"| {r['amount']:.0%} | {r['global_agreement_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 准确率对比",
            "",
            "| amount | 方法 | 剪枝后 acc | 微调后 acc | 全局稀疏度 |",
            "|--------|------|------------|------------|------------|",
        ]
    )
    for row in sorted(rows, key=lambda x: (x["amount"], x["method"])):
        lines.append(
            f"| {row['amount']:.0%} | {row['method']} | "
            f"{row['acc_after_prune']:.2f}% | {row['acc_after_finetune']:.2f}% | "
            f"{row['global_sparsity']:.2f}% |"
        )

    lines.extend(["", "## 简要结论", ""])
    for amount in config.PRUNE_AMOUNTS:
        off = next(
            (r for r in rows if r["amount"] == amount and r["method"] == "official"),
            None,
        )
        cus = next(
            (r for r in rows if r["amount"] == amount and r["method"] == "custom"),
            None,
        )
        if off and cus:
            diff_prune = cus["acc_after_prune"] - off["acc_after_prune"]
            diff_ft = cus["acc_after_finetune"] - off["acc_after_finetune"]
            mask_ag = next(
                (m["global_agreement_pct"] for m in mask_reports if m["amount"] == amount),
                0.0,
            )
            lines.append(
                f"- **{amount:.0%}**：mask 一致率 {mask_ag:.2f}%；"
                f"剪枝后 acc 差 {diff_prune:+.2f}%；微调后 acc 差 {diff_ft:+.2f}%"
            )

    lines.append("")
    return "\n".join(lines)


def save_analysis_report(
    rows: list[dict],
    baseline_acc: float,
    mask_reports: list[dict],
    path: Path | None = None,
) -> Path:
    out = path or (config.TABLE_DIR / "pruning_comparison_report.md")
    out.write_text(
        build_experiment_summary(rows, baseline_acc, mask_reports),
        encoding="utf-8",
    )
    return out
