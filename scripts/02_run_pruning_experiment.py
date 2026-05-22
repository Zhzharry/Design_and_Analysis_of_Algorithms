"""
阶段二：L1 剪枝仿真实验 — Baseline / 官方 / 自研 三者对比。

- official: torch.nn.utils.prune.l1_unstructured
- custom:   自研 L1 掩码仿真（src/pruning/l1_core.py + custom.py）

用法:
  conda activate exp_1
  python scripts/02_run_pruning_experiment.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from src import config
from src.data import get_mnist_loaders
from src.models import LeNetMNIST, count_parameters
from src.models.lenet import clear_pruning
from src.pruning import (
    apply_custom_l1_pruning,
    apply_official_l1_pruning,
    print_sparsity_report,
)
from src.pruning.custom import reapply_custom_masks
from src.pruning.analysis import (
    compare_masks_on_baseline,
    save_analysis_report,
)
from src.training import evaluate, get_device, train_one_epoch
from src.utils import ensure_dirs, set_seed, tqdm_iter
from src.visualization import plot_comparison_results


def fresh_model(device: torch.device) -> LeNetMNIST:
    from src.utils.io import load_baseline_weights

    model = LeNetMNIST().to(device)
    load_baseline_weights(model)
    clear_pruning(model)
    return model


def run_one_trial(
    *,
    method: str,
    amount: float,
    device: torch.device,
    train_loader,
    test_loader,
    criterion: nn.Module,
    param_count: int,
    trial_bar=None,
) -> dict:
    if trial_bar is not None and hasattr(trial_bar, "set_postfix"):
        trial_bar.set_postfix(amount=f"{amount:.0%}", method=method)

    model = fresh_model(device)
    if method == "official":
        apply_official_l1_pruning(model, amount)
    elif method == "custom":
        apply_custom_l1_pruning(model, amount)
    else:
        raise ValueError(f"未知方法: {method}")

    global_sp = print_sparsity_report(model, amount, method=method)
    _, acc_prune, infer_time = evaluate(
        model,
        test_loader,
        None,
        device,
        measure_time=True,
        desc=f"[{method}] 剪枝后测试",
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config.FINETUNE_LR)
    after_step = reapply_custom_masks if method == "custom" else None
    finetune_bar = tqdm_iter(
        range(1, config.FINETUNE_EPOCHS + 1),
        desc=f"[{method}] 微调",
        leave=False,
        unit="epoch",
    )
    for ep in finetune_bar:
        train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            after_step_hook=after_step,
            desc=f"[{method}] 微调 Epoch {ep}",
        )

    _, acc_ft = evaluate(
        model,
        test_loader,
        criterion,
        device,
        desc=f"[{method}] 微调后测试",
    )

    if trial_bar is not None and hasattr(trial_bar, "set_postfix"):
        trial_bar.set_postfix(
            amount=f"{amount:.0%}",
            method=method,
            prune=f"{acc_prune:.1f}%",
            finetune=f"{acc_ft:.1f}%",
        )

    return {
        "method": method,
        "amount": amount,
        "global_sparsity": global_sp,
        "param_count": param_count,
        "acc_after_prune": acc_prune,
        "acc_after_finetune": acc_ft,
        "infer_time_sec": infer_time,
    }


def main() -> None:
    ensure_dirs()
    set_seed(config.SEED)
    device = get_device()

    if not config.BASELINE_CKPT.exists():
        raise FileNotFoundError(
            f"缺少 {config.BASELINE_CKPT}，请先运行 scripts/01_train_baseline.py"
        )
    baseline_ckpt = torch.load(
        config.BASELINE_CKPT, map_location="cpu", weights_only=False
    )
    baseline_acc = float(baseline_ckpt["test_acc"])
    param_count = int(
        baseline_ckpt.get("param_count", count_parameters(LeNetMNIST()))
    )

    print("=" * 60)
    print("阶段二：官方 vs 自研 L1 剪枝对比实验")
    print(f"  PyTorch {torch.__version__} | 设备 {device}")
    print(f"  Baseline（未剪枝）测试准确率: {baseline_acc:.2f}%")
    print(f"  参数量: {param_count:,}")
    print("=" * 60)

    train_loader, test_loader = get_mnist_loaders()
    criterion = nn.CrossEntropyLoss()
    results: list[dict] = []
    mask_reports: list[dict] = []

    print("\n>>> 掩码一致性检验（官方 vs 自研）")
    mask_bar = tqdm_iter(
        config.PRUNE_AMOUNTS,
        desc="掩码一致性",
        unit="组",
    )
    for amount in mask_bar:
        report = compare_masks_on_baseline(amount, device)
        mask_reports.append(report)
        if hasattr(mask_bar, "set_postfix"):
            mask_bar.set_postfix(
                amount=f"{amount:.0%}",
                agree=f"{report['global_agreement_pct']:.1f}%",
            )
        else:
            print(
                f"  amount={amount:.0%} | "
                f"全局 mask 一致率: {report['global_agreement_pct']:.2f}%"
            )

    methods = ("official", "custom")
    trials = [(a, m) for a in config.PRUNE_AMOUNTS for m in methods]
    trial_bar = tqdm_iter(trials, desc="剪枝对比实验", unit="trial")

    for amount, method in trial_bar:
        mask_ag = next(
            m["global_agreement_pct"]
            for m in mask_reports
            if m["amount"] == amount
        )
        row = run_one_trial(
            method=method,
            amount=amount,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            criterion=criterion,
            param_count=param_count,
            trial_bar=trial_bar,
        )
        row["mask_agreement_pct"] = mask_ag
        row["drop_vs_baseline"] = baseline_acc - row["acc_after_finetune"]
        results.append(row)

    fieldnames = [
        "method",
        "amount",
        "global_sparsity",
        "mask_agreement_pct",
        "param_count",
        "acc_after_prune",
        "acc_after_finetune",
        "drop_vs_baseline",
        "infer_time_sec",
    ]
    with config.RESULTS_COMPARISON_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    with config.RESULTS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        legacy_fields = [
            "amount",
            "global_sparsity",
            "param_count",
            "acc_after_prune",
            "acc_after_finetune",
            "drop_vs_baseline",
            "infer_time_sec",
        ]
        writer = csv.DictWriter(f, fieldnames=legacy_fields)
        writer.writeheader()
        for row in results:
            if row["method"] == "official":
                writer.writerow({k: row[k] for k in legacy_fields})

    with config.MASK_AGREEMENT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["amount", "global_agreement_pct"]
        )
        writer.writeheader()
        for m in mask_reports:
            writer.writerow(
                {
                    "amount": m["amount"],
                    "global_agreement_pct": m["global_agreement_pct"],
                }
            )

    figure_paths = plot_comparison_results(results, baseline_acc)
    report_path = save_analysis_report(results, baseline_acc, mask_reports)

    print("\n" + "=" * 60)
    print("实验完成")
    print(f"  对比表: {config.RESULTS_COMPARISON_CSV}")
    print(f"  掩码一致率: {config.MASK_AGREEMENT_CSV}")
    print(f"  分析报告: {report_path}")
    print(f"  对比图共 {len(figure_paths)} 张 -> {config.FIGURE_PRUNING_DIR}")
    for p in figure_paths:
        print(f"    - {p.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
