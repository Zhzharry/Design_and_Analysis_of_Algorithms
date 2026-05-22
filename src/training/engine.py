import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.progress import tqdm_iter


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    after_step_hook=None,
    desc: str = "训练",
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm_iter(loader, desc=desc, leave=False, unit="batch")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        if after_step_hook is not None:
            after_step_hook(model)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += bs

        if hasattr(pbar, "set_postfix"):
            pbar.set_postfix(
                loss=f"{total_loss / total:.4f}",
                acc=f"{100.0 * correct / total:.1f}%",
                refresh=False,
            )

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
    *,
    measure_time: bool = False,
    desc: str = "评估",
) -> tuple[float, float] | tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    elapsed = 0.0

    pbar = tqdm_iter(loader, desc=desc, leave=False, unit="batch")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        if measure_time:
            t0 = time.perf_counter()
        outputs = model(images)
        if measure_time:
            elapsed += time.perf_counter() - t0
        if criterion is not None:
            total_loss += criterion(outputs, labels).item() * labels.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

        if hasattr(pbar, "set_postfix"):
            pbar.set_postfix(acc=f"{100.0 * correct / total:.1f}%", refresh=False)

    acc = 100.0 * correct / total
    avg_loss = (total_loss / total) if criterion is not None else 0.0
    if measure_time:
        return avg_loss, acc, elapsed
    return avg_loss, acc
