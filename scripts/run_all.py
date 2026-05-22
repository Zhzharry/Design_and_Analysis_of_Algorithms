"""
一键运行：阶段一 Baseline + 阶段二剪枝实验。

用法:
  conda activate exp_1
  python scripts/run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
scripts = [
    ROOT / "scripts" / "01_train_baseline.py",
    ROOT / "scripts" / "02_run_pruning_experiment.py",
    ROOT / "scripts" / "03_analyze_deployment_benefits.py",
]

for script in scripts:
    print(f"\n>>> 运行 {script.name}\n")
    rc = subprocess.call([sys.executable, str(script)], cwd=str(ROOT))
    if rc != 0:
        sys.exit(rc)

print("\n>>> 全流程结束。")
