"""兼容旧导入：官方剪枝。"""
from src.pruning.official import apply_official_l1_pruning

apply_l1_pruning = apply_official_l1_pruning

__all__ = ["apply_l1_pruning", "apply_official_l1_pruning"]
