"""部署收益仿真：文件体积 / 内存 / 推理，相对 Baseline 对比。"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import torch
import torch.nn.utils.prune as prune

from src import config
from src.data import get_mnist_loaders
from src.deployment.benchmark import (
    benchmark_dense_forward,
    benchmark_fc_sparse_vs_dense,
    estimate_flops_ratio,
    measure_peak_rss_mb,
)
from src.deployment.sparse_io import (
    count_nonzeros,
    estimate_dense_memory_bytes,
    estimate_sparse_memory_bytes,
    file_size_kb,
    save_dense_checkpoint,
    save_sparse_npz,
)
from src.models import LeNetMNIST, count_parameters
from src.models.lenet import clear_pruning, prune_target_modules
from src.pruning.official import apply_official_l1_pruning
from src.training import get_device
from src.utils.io import load_baseline_weights
from src.utils.seed import set_seed
from src.visualization.deployment_plots import plot_deployment_benefits


def _pruned_state_dict(amount: float, device: torch.device) -> dict:
    model = LeNetMNIST().to(device)
    load_baseline_weights(model)
    clear_pruning(model)
    apply_official_l1_pruning(model, amount)
    for module, name in prune_target_modules(model):
        if prune.is_pruned(module):
            prune.remove(module, name)
    return copy.deepcopy(model.state_dict())


def run_deployment_analysis() -> tuple[list[dict], Path, list[Path]]:
    set_seed(config.SEED)
    device = get_device()
    ensure_ckpt = config.BASELINE_CKPT.exists()
    if not ensure_ckpt:
        raise FileNotFoundError("请先运行 01_train_baseline.py")

    deploy_dir = config.CHECKPOINT_DIR / "deployment"
    deploy_dir.mkdir(parents=True, exist_ok=True)

    baseline_model = LeNetMNIST().to(device)
    load_baseline_weights(baseline_model)
    baseline_sd = baseline_model.state_dict()

    baseline_dense_path = deploy_dir / "baseline_dense.pth"
    save_dense_checkpoint(baseline_sd, baseline_dense_path, {"role": "baseline"})

    _, test_loader = get_mnist_loaders()
    baseline_infer = benchmark_dense_forward(baseline_model, test_loader, device)
    baseline_flops_ratio = 1.0
    baseline_file_kb = file_size_kb(baseline_dense_path)
    baseline_mem_dense = estimate_dense_memory_bytes(baseline_sd)
    baseline_mem_sparse_est = estimate_sparse_memory_bytes(baseline_sd)
    baseline_nnz = count_nonzeros(baseline_sd)
    baseline_params = count_parameters(baseline_model)
    rss_before = measure_peak_rss_mb()

    rows: list[dict] = []

    for amount in config.PRUNE_AMOUNTS:
        sd = _pruned_state_dict(amount, device)
        tag = f"pruned_{int(amount * 100)}"

        dense_path = deploy_dir / f"{tag}_dense.pth"
        sparse_path = deploy_dir / f"{tag}_sparse.npz"
        save_dense_checkpoint(sd, dense_path, {"amount": amount})
        save_sparse_npz(sd, sparse_path)

        dense_kb = file_size_kb(dense_path)
        sparse_kb = file_size_kb(sparse_path)
        mem_dense = estimate_dense_memory_bytes(sd)
        mem_sparse = estimate_sparse_memory_bytes(sd)
        nnz = count_nonzeros(sd)
        sparsity = 100.0 * (1.0 - nnz / baseline_params)

        model = LeNetMNIST().to(device)
        model.load_state_dict(sd)
        infer_sec = benchmark_dense_forward(model, test_loader, device)
        flops_ratio = estimate_flops_ratio(model)
        fc_bench = benchmark_fc_sparse_vs_dense(model, test_loader, device)
        rss_after = measure_peak_rss_mb()

        rows.append(
            {
                "amount": amount,
                "sparsity_pct": sparsity,
                "nnz": nnz,
                "file_baseline_kb": baseline_file_kb,
                "file_dense_kb": dense_kb,
                "file_sparse_kb": sparse_kb,
                "file_sparse_vs_baseline_ratio": sparse_kb / baseline_file_kb,
                "file_dense_vs_baseline_ratio": dense_kb / baseline_file_kb,
                "mem_baseline_dense_kb": baseline_mem_dense / 1024,
                "mem_baseline_sparse_est_kb": baseline_mem_sparse_est / 1024,
                "mem_dense_kb": mem_dense / 1024,
                "mem_sparse_est_kb": mem_sparse / 1024,
                "mem_sparse_vs_baseline_ratio": mem_sparse / baseline_mem_dense,
                "infer_baseline_sec": baseline_infer,
                "infer_pruned_dense_sec": infer_sec,
                "infer_ratio_vs_baseline": infer_sec / baseline_infer,
                "flops_ratio_vs_baseline": flops_ratio,
                "fc1_speedup": fc_bench["fc1_speedup"],
                "fc2_speedup": fc_bench["fc2_speedup"],
                "fc_avg_speedup": fc_bench["fc_avg_speedup"],
                "rss_baseline_mb": rss_before,
                "rss_after_load_mb": rss_after,
            }
        )

    csv_path = config.TABLE_DIR / "deployment_benefits.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    figure_paths = plot_deployment_benefits(rows, baseline_file_kb, baseline_mem_dense / 1024)
    return rows, csv_path, figure_paths
