import torch.nn as nn

from src.models.lenet import LeNetMNIST


def _layer_zero_stats(module: nn.Module) -> tuple[float, int, int]:
    w = module.weight.detach()
    zeros = (w == 0).sum().item()
    total = w.numel()
    pct = 100.0 * zeros / total if total else 0.0
    return pct, zeros, total


def layer_sparsities(model: LeNetMNIST) -> dict[str, float]:
    names = ["conv1", "conv2", "fc1", "fc2"]
    modules = [model.conv1, model.conv2, model.fc1, model.fc2]
    return {name: _layer_zero_stats(m)[0] for name, m in zip(names, modules)}


def global_sparsity(model: LeNetMNIST) -> float:
    zeros = total = 0
    for m in (model.conv1, model.conv2, model.fc1, model.fc2):
        z, t = (m.weight == 0).sum().item(), m.weight.numel()
        zeros += z
        total += t
    return 100.0 * zeros / total if total else 0.0


def print_sparsity_report(
    model: LeNetMNIST, amount: float, *, method: str = ""
) -> float:
    tag = f" [{method}]" if method else ""
    print(f"  设定剪枝比例 amount = {amount:.0%}{tag}")
    for name, pct in layer_sparsities(model).items():
        print(f"    {name} 稀疏度: {pct:.2f}%")
    g = global_sparsity(model)
    print(f"    全局稀疏度: {g:.2f}%")
    return g
