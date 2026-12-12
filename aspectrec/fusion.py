"""Kết hợp điểm và lấy top-K (mục 7.2 của đề xuất).

Score(u, i) = z(S_LightGCN) + β·z(S_PPR) + γ·z(S_Aspect), z chuẩn hóa theo từng người dùng trên toàn bộ sản phẩm.
"""
from __future__ import annotations

import numpy as np


def zscore_rows(M: np.ndarray) -> np.ndarray:
    """Chuẩn hóa z theo hàng. Hàng hằng số (ví dụ người dùng không có hồ sơ khía cạnh) -> 0."""
    M = np.asarray(M, dtype=float)
    mu = M.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True)
    return np.divide(M - mu, sd, out=np.zeros_like(M), where=sd > 0)


def fuse(components: dict[str, np.ndarray], weights: dict[str, float]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Trả về (điểm tổng, đóng góp từng thành phần = trọng số · z). Thành phần trọng số 0 bị bỏ qua."""
    contrib = {n: w * zscore_rows(components[n]) for n, w in weights.items() if w}
    total = sum(contrib.values()) if contrib else np.zeros(next(iter(components.values())).shape)
    return total, contrib


def top_k(scores: np.ndarray, k: int, exclude: list[set[int]] | None = None) -> np.ndarray:
    """Chỉ số top-K mỗi hàng, đã loại sản phẩm người dùng tương tác trong train."""
    s = np.array(scores, dtype=float, copy=True)
    if exclude:
        for r, cols in enumerate(exclude):
            if cols:
                s[r, list(cols)] = -np.inf
    k = min(k, s.shape[1])
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(s, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)
