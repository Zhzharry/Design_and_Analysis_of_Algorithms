"""
阶段一：训练 MNIST Baseline 并保存 checkpoint。

用法（在项目根目录）:
  conda activate exp_1
  python scripts/01_train_baseline.py
"""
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
from src.training import evaluate, get_device, train_one_epoch
from src.utils import ensure_dirs, save_checkpoint, set_seed, tqdm_iter
from src.visualization import plot_baseline_curve


def main() -> None:
    ensure_dirs()
    set_seed(config.SEED)
    device = get_device()

    print("=" * 60)
    print("阶段一：Baseline 训练")
    print(f"  PyTorch {torch.__version__} | 设备 {device}")
    print("=" * 60)

    train_loader, test_loader = get_mnist_loaders()
    model = LeNetMNIST().to(device)
    n_params = count_parameters(model)
    print(f"  模型参数量: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.BASELINE_LR)

    train_accs, test_accs = [], []
    epoch_bar = tqdm_iter(
        range(1, config.BASELINE_EPOCHS + 1),
        desc="Baseline 训练",
        unit="epoch",
    )
    for epoch in epoch_bar:
        if hasattr(epoch_bar, "set_description"):
            epoch_bar.set_description(f"Baseline Epoch {epoch}/{config.BASELINE_EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            desc=f"Epoch {epoch} 训练",
        )
        _, test_acc = evaluate(
            model, test_loader, criterion, device, desc=f"Epoch {epoch} 测试"
        )
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if hasattr(epoch_bar, "set_postfix"):
            epoch_bar.set_postfix(
                train_acc=f"{train_acc:.2f}%",
                test_acc=f"{test_acc:.2f}%",
                loss=f"{train_loss:.4f}",
            )
        else:
            print(
                f"  Epoch {epoch}/{config.BASELINE_EPOCHS} | "
                f"train loss {train_loss:.4f} acc {train_acc:.2f}% | "
                f"test acc {test_acc:.2f}%"
            )

    save_checkpoint(
        config.BASELINE_CKPT,
        model,
        epoch=config.BASELINE_EPOCHS,
        test_acc=test_accs[-1],
        extra={"train_accs": train_accs, "test_accs": test_accs},
    )
    fig_path = plot_baseline_curve(train_accs, test_accs)
    print(f"\n  已保存权重: {config.BASELINE_CKPT}")
    print(f"  已保存曲线: {fig_path}")
    print(f"  最终测试准确率: {test_accs[-1]:.2f}%")


if __name__ == "__main__":
    main()
