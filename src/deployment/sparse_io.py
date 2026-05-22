"""稀疏存储：将剪枝后权重存为仅非零值 + 索引，对比 Baseline 稠密体积。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def count_nonzeros(state_dict: dict) -> int:
    return sum((v != 0).sum().item() for v in state_dict.values() if v.is_floating_point())


def estimate_dense_memory_bytes(state_dict: dict) -> int:
    """稠密加载：每个 float32 参数 4 字节（与 Baseline 相同假设）。"""
    return sum(v.numel() * 4 for v in state_dict.values() if v.is_floating_point())


def estimate_sparse_memory_bytes(state_dict: dict) -> int:
    """稀疏驻留：非零值 + 多维索引（int32）。"""
    total = 0
    for tensor in state_dict.values():
        if not tensor.is_floating_point():
            continue
        arr = tensor.detach().cpu().numpy()
        nnz = int(np.count_nonzero(arr))
        if arr.size <= 64:
            total += arr.size * 4
        else:
            total += nnz * 4 + nnz * arr.ndim * 4
    return total


def _tensor_to_sparse_arrays(key: str, arr: np.ndarray) -> dict[str, np.ndarray]:
    """转为 npz 可存的数组字典。"""
    prefix = key.replace(".", "_")
    nz = arr != 0
    if not nz.any():
        return {
            f"{prefix}_shape": np.array(arr.shape, dtype=np.int32),
            f"{prefix}_empty": np.array([1], dtype=np.int8),
        }
    return {
        f"{prefix}_shape": np.array(arr.shape, dtype=np.int32),
        f"{prefix}_indices": np.vstack(np.where(nz)).astype(np.int32),
        f"{prefix}_values": arr[nz].astype(np.float32),
    }


def save_sparse_npz(state_dict: dict, path: Path) -> None:
    """npz 压缩存储，仅非零权重 + 索引。"""
    path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for key, tensor in state_dict.items():
        if not tensor.is_floating_point():
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            arrays[key.replace(".", "_") + "_dense"] = arr
            continue
        arr = tensor.detach().cpu().numpy()
        if arr.size > 32:
            arrays.update(_tensor_to_sparse_arrays(key, arr))
        else:
            arrays[key.replace(".", "_")] = arr.astype(np.float32)
    np.savez_compressed(path, **arrays)


def save_dense_checkpoint(state_dict: dict, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": state_dict}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def file_size_kb(path: Path) -> float:
    if not path.exists():
        alt = path.with_suffix(".npz")
        if alt.exists():
            path = alt
        else:
            return 0.0
    return path.stat().st_size / 1024.0
