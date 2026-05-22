"""LeNet 风格 MNIST 分类器（2 Conv + 2 FC）。"""
import torch.nn as nn
import torch.nn.utils.prune as prune


class LeNetMNIST(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5)
        self.fc1 = nn.Linear(32 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 10)
        self.pool = nn.MaxPool2d(2)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def prune_target_modules(model: LeNetMNIST) -> list[tuple[nn.Module, str]]:
    """方案 A：各层 weight 使用相同 amount 的剪枝目标。"""
    return [
        (model.conv1, "weight"),
        (model.conv2, "weight"),
        (model.fc1, "weight"),
        (model.fc2, "weight"),
    ]


def clear_pruning(model: LeNetMNIST) -> None:
    """移除官方/自研剪枝状态，恢复普通 Parameter（每次实验重启前调用）。"""
    from src.pruning.custom import clear_custom_pruning

    clear_custom_pruning(model)
    for module, name in prune_target_modules(model):
        if prune.is_pruned(module):
            prune.remove(module, name)
