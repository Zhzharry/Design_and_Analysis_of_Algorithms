"""将 outputs/figures 根目录下散落的旧图移入分类子文件夹。"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config

RULES = [
    ("baseline_training", config.FIGURE_BASELINE_DIR),
    ("comparison_", config.FIGURE_PRUNING_DIR),
    ("pruning_vs_", config.FIGURE_PRUNING_DIR),
    ("sparsity_vs_", config.FIGURE_PRUNING_DIR),
    ("deployment_", config.FIGURE_DEPLOYMENT_DIR),
]


def main() -> None:
    for d in (
        config.FIGURE_BASELINE_DIR,
        config.FIGURE_PRUNING_DIR,
        config.FIGURE_DEPLOYMENT_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    moved = 0
    for png in config.FIGURE_DIR.glob("*.png"):
        dest_dir = None
        for prefix, folder in RULES:
            if png.name.startswith(prefix) or prefix in png.name:
                dest_dir = folder
                break
        if dest_dir is None:
            continue
        target = dest_dir / png.name
        if target.exists():
            continue
        shutil.move(str(png), str(target))
        print(f"  移动: {png.name} -> {dest_dir.name}/")
        moved += 1

    print(f"完成，共移动 {moved} 个文件。")


if __name__ == "__main__":
    main()
