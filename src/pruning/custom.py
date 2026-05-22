"""自研 L1 非结构化剪枝（与官方同原理，手写掩码 + 梯度屏蔽）。"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from src.models.lenet import LeNetMNIST, prune_target_modules
from src.pruning.l1_core import compute_l1_unstructured_mask

_CUSTOM_MASK_SUFFIX = "_custom_mask"


def _mask_buffer_name(param_name: str) -> str:
    return param_name + _CUSTOM_MASK_SUFFIX


def apply_custom_l1_pruning(model: LeNetMNIST, amount: float) -> None:
    """
    自研仿真：按 L1 幅度生成 mask，weight = w * mask；
    微调时仅对被剪位置梯度置零（与 PyTorch 官方 hook 行为一致）。
    """
    clear_custom_pruning(model)
    for module, name in prune_target_modules(model):
        _prune_module_custom(module, name, amount)


def _prune_module_custom(module: nn.Module, param_name: str, amount: float) -> None:
    param: nn.Parameter = getattr(module, param_name)
    w = param.detach().clone()
    mask = compute_l1_unstructured_mask(w, amount)
    mask_name = _mask_buffer_name(param_name)

    module.register_buffer(mask_name, mask)
    param.data.copy_(w * mask)

    def grad_hook(grad: Tensor) -> Tensor:
        return grad * mask

    handle = param.register_hook(grad_hook)
    module._custom_hook_handles = [handle]


def reapply_custom_masks(model: LeNetMNIST) -> None:
    """每个 batch 后将被剪权重重新置零，防止数值漂移。"""
    for module, name in prune_target_modules(model):
        mask_name = _mask_buffer_name(name)
        if not hasattr(module, mask_name):
            continue
        mask = getattr(module, mask_name)
        getattr(module, name).data.mul_(mask)


def clear_custom_pruning(model: LeNetMNIST) -> None:
    for module, _ in prune_target_modules(model):
        if hasattr(module, "_custom_hook_handles"):
            for h in module._custom_hook_handles:
                h.remove()
            del module._custom_hook_handles
        mask_name = _mask_buffer_name("weight")
        if mask_name in module._buffers:
            del module._buffers[mask_name]


def extract_custom_masks(model: LeNetMNIST) -> dict[str, Tensor]:
    masks: dict[str, Tensor] = {}
    for layer_name, module in zip(
        ["conv1", "conv2", "fc1", "fc2"],
        [model.conv1, model.conv2, model.fc1, model.fc2],
    ):
        mask_name = _mask_buffer_name("weight")
        if hasattr(module, mask_name):
            masks[layer_name] = getattr(module, mask_name).detach().clone()
    return masks
