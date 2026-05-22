from pathlib import Path

import torch
from torch import nn

from src import config


def ensure_dirs() -> None:
    for d in (
        config.DATA_DIR,
        config.CHECKPOINT_DIR,
        config.FIGURE_DIR,
        config.FIGURE_BASELINE_DIR,
        config.FIGURE_PRUNING_DIR,
        config.FIGURE_DEPLOYMENT_DIR,
        config.TABLE_DIR,
        config.LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    epoch: int,
    test_acc: float,
    extra: dict | None = None,
) -> None:
    payload = {
        "epoch": epoch,
        "test_acc": test_acc,
        "state_dict": model.state_dict(),
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_baseline_weights(model: nn.Module, ckpt_path: Path | None = None) -> dict:
    """从 baseline 检查点加载权重（不含剪枝 mask）。"""
    path = ckpt_path or config.BASELINE_CKPT
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 baseline 权重: {path}\n请先运行: python scripts/01_train_baseline.py"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt
