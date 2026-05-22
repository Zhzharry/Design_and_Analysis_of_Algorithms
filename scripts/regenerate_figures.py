"""从已有 CSV 重新生成全部对比图（无需重跑训练）。"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src import config
from src.visualization import plot_comparison_results


def main() -> None:
    rows = list(
        csv.DictReader(config.RESULTS_COMPARISON_CSV.open(encoding="utf-8-sig"))
    )
    for r in rows:
        r["amount"] = float(r["amount"])
        r["global_sparsity"] = float(r["global_sparsity"])
        r["mask_agreement_pct"] = float(r["mask_agreement_pct"])
        r["param_count"] = int(r["param_count"])
        r["acc_after_prune"] = float(r["acc_after_prune"])
        r["acc_after_finetune"] = float(r["acc_after_finetune"])
        r["drop_vs_baseline"] = float(r["drop_vs_baseline"])
        r["infer_time_sec"] = float(r["infer_time_sec"])

    ckpt = torch.load(config.BASELINE_CKPT, map_location="cpu", weights_only=False)
    paths = plot_comparison_results(rows, float(ckpt["test_acc"]))
    print(f"已生成 {len(paths)} 张对比图:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
