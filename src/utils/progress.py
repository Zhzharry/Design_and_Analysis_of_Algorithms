"""进度条工具（基于 tqdm）。"""
from __future__ import annotations

from typing import Iterable, TypeVar

from src import config

T = TypeVar("T")

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None


def tqdm_iter(
    iterable: Iterable[T],
    *,
    desc: str = "",
    total: int | None = None,
    leave: bool = True,
    unit: str = "it",
    position: int | None = None,
) -> Iterable[T]:
    """在 SHOW_PROGRESS 开启时包装 tqdm，否则返回原迭代器。"""
    if not config.SHOW_PROGRESS or _tqdm is None:
        return iterable
    kwargs = {"desc": desc, "leave": leave, "unit": unit}
    if total is not None:
        kwargs["total"] = total
    if position is not None:
        kwargs["position"] = position
    return _tqdm(iterable, **kwargs)
