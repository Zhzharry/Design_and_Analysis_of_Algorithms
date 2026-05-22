"""推理耗时、稀疏 FC 加速、理论 FLOPs 估算（均相对 Baseline）。"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from torch.utils.data import DataLoader

from src.models.lenet import LeNetMNIST


def _one_batch(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    return next(iter(loader))


@torch.no_grad()
def benchmark_dense_forward(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    rounds: int = 30,
    warmup: int = 5,
) -> float:
    """完整模型稠密前向总耗时（秒）。"""
    model.eval()
    images, _ = _one_batch(loader)
    images = images.to(device)

    for _ in range(warmup):
        model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rounds):
        model(images)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def benchmark_fc_sparse_vs_dense(
    model: LeNetMNIST,
    loader: DataLoader,
    device: torch.device,
    *,
    rounds: int = 500,
    warmup: int = 50,
) -> dict[str, float]:
    """
    在 fc1 输入特征上对比稠密 Linear vs CSR 稀疏乘。
    用于体现「稀疏计算」在剪枝后的潜在加速（卷积仍稠密，此处仅 FC）。
    """
    model.eval()
    images, _ = _one_batch(loader)
    images = images.to(device)
    with torch.no_grad():
        x = model.pool(model.act(model.conv1(images)))
        x = model.pool(model.act(model.conv2(x)))
        x_flat = x.view(x.size(0), -1)
        h1 = model.act(model.fc1(x_flat))
        x_fc1 = x_flat.cpu().numpy()
        h1_np = h1.cpu().numpy()

    layer_inputs = {"fc1": x_fc1, "fc2": h1_np}
    results = {}
    for name, linear in [("fc1", model.fc1), ("fc2", model.fc2)]:
        x_np = layer_inputs[name]
        W = linear.weight.detach().cpu().numpy()
        b = linear.bias.detach().cpu().numpy()
        W_csr = sparse.csr_matrix(W)

        for _ in range(warmup):
            _ = W @ x_np.T
            _ = W_csr @ x_np.T

        t0 = time.perf_counter()
        for _ in range(rounds):
            _ = W @ x_np.T + b[:, None]
        t_dense = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(rounds):
            _ = W_csr @ x_np.T + b[:, None]
        t_sparse = time.perf_counter() - t0

        speedup = t_dense / t_sparse if t_sparse > 0 else 1.0
        results[f"{name}_dense_sec"] = t_dense
        results[f"{name}_sparse_sec"] = t_sparse
        results[f"{name}_speedup"] = speedup
        results[f"{name}_sparsity_pct"] = 100.0 * (1.0 - np.count_nonzero(W) / W.size)

    results["fc_avg_speedup"] = (results["fc1_speedup"] + results["fc2_speedup"]) / 2.0
    return results


def estimate_flops_ratio(model: LeNetMNIST) -> float:
    """
    按权重非零比例估算相对 Baseline 的 MAC 比例（卷积+全连接权重 MAC）。
    相对 Baseline 满权重 = 1.0。
    """
    macs = 0
    nz = 0
    for module in [model.conv1, model.conv2, model.fc1, model.fc2]:
        w = module.weight.detach()
        macs += w.numel()
        nz += (w != 0).sum().item()
    return nz / macs if macs else 1.0


def measure_peak_rss_mb() -> float | None:
    """当前进程 RSS（MB），需 psutil。"""
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        return None
