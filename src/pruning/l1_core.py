"""L1 非结构化剪枝的核心数学逻辑（与 PyTorch 官方 topk 策略一致）。"""
import torch
from torch import Tensor


def compute_l1_unstructured_mask(weight: Tensor, amount: float) -> Tensor:
    """
    按 |w| 从小到大剪掉 amount 比例的连接，返回 0/1 掩码（1=保留，0=剪除）。

    与 ``torch.nn.utils.prune.l1_unstructured`` 相同思路：
    在展平后的权重中取绝对值最小的 ``int(amount * numel)`` 个置零。
    """
    if amount <= 0:
        return torch.ones_like(weight)
    if amount >= 1:
        return torch.zeros_like(weight)

    w = weight.detach()
    n_prune = int(amount * w.numel())
    if n_prune <= 0:
        return torch.ones_like(w)
    if n_prune >= w.numel():
        return torch.zeros_like(w)

    flat_abs = w.abs().reshape(-1)
    _, indices = torch.topk(flat_abs, k=n_prune, largest=False)
    mask = torch.ones(w.numel(), device=w.device, dtype=w.dtype).reshape_as(w)
    mask.reshape(-1)[indices] = 0
    return mask
