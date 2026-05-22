"""PyTorch 官方 API 实现的 L1 非结构化剪枝。"""
import torch.nn.utils.prune as prune
from torch import Tensor

from src.models.lenet import LeNetMNIST, prune_target_modules


def apply_official_l1_pruning(model: LeNetMNIST, amount: float) -> None:
    """调用 ``prune.l1_unstructured``，对各层 weight 施加相同 amount。"""
    for module, name in prune_target_modules(model):
        prune.l1_unstructured(module, name=name, amount=amount)


def extract_official_masks(model: LeNetMNIST) -> dict[str, Tensor]:
    """剪枝后读取官方 weight_mask（用于与自研实现对比）。"""
    masks: dict[str, Tensor] = {}
    name_map = {
        "conv1": model.conv1,
        "conv2": model.conv2,
        "fc1": model.fc1,
        "fc2": model.fc2,
    }
    for layer_name, module in name_map.items():
        buf_name = "weight_mask"
        if hasattr(module, buf_name):
            masks[layer_name] = getattr(module, buf_name).detach().clone()
    return masks
