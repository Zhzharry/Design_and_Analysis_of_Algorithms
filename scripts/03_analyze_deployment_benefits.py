"""
阶段三：部署收益仿真（文件变小 / 省内存 / 推理加速潜力）。

相对 Baseline 对比：
  - 稠密 .pth vs 稀疏存储体积
  - 权重内存估算
  - 完整稠密推理 vs FC 稀疏乘加速 vs 理论 FLOPs

用法:
  conda activate exp_1
  python scripts/03_analyze_deployment_benefits.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.deployment import run_deployment_analysis
from src.utils import ensure_dirs


def main() -> None:
    ensure_dirs()
    print("=" * 60)
    print("阶段三：剪枝部署收益仿真（相对 Baseline）")
    print("=" * 60)

    rows, csv_path, figures = run_deployment_analysis()

    print(f"\n  数据表: {csv_path}")
    print(f"  检查点样例: {config.CHECKPOINT_DIR / 'deployment'}")
    print(f"  对比图共 {len(figures)} 张 -> {config.FIGURE_DEPLOYMENT_DIR}")
    for p in figures:
        print(f"    - {p.name}")

    if rows:
        r50 = next((r for r in rows if r["amount"] == 0.5), rows[2])
        print("\n  示例 (50% 剪枝 vs Baseline):")
        print(f"    稀疏文件体积比: {r50['file_sparse_vs_baseline_ratio']:.2f}")
        print(f"    稀疏内存估算比: {r50['mem_sparse_vs_baseline_ratio']:.2f}")
        print(f"    FC 平均加速比:  {r50['fc_avg_speedup']:.2f}x")
        print(f"    理论 MAC 比例: {r50['flops_ratio_vs_baseline']*100:.1f}%")

    print("=" * 60)


if __name__ == "__main__":
    main()
