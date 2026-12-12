"""Đồ thị dị thể người dùng – sản phẩm – khía cạnh và Personalized PageRank theo lô (mục 6 của đề xuất).

Thứ tự nút: người dùng [0, nu), sản phẩm [nu, nu + ni), khía cạnh [nu + ni, nu + ni + na).
Cạnh vô hướng:
- người dùng – sản phẩm: 1 cho mỗi cặp trong dữ liệu học;
- người dùng – khía cạnh: λ · số review của người dùng có nhắc khía cạnh;
- sản phẩm – khía cạnh: λ · số lần được khen (n⁺). PageRank không nhận trọng số âm.
λ = 0 nghĩa là chỉ còn đồ thị người dùng – sản phẩm (cấu hình B).

PPR với xác suất quay lại α, khởi tạo tại nút người dùng:  r ← α·e_u + (1 − α)·A·D⁻¹·r.
Chạy bằng torch (GPU nếu có), scipy, hoặc numpy (chậm, chỉ để test).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aspectrec.cfdata import CFData


@dataclass
class Graph:
    n_users: int
    n_items: int
    n_aspects: int
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    lam: float

    @property
    def n(self) -> int:
        return self.n_users + self.n_items + self.n_aspects

    @property
    def deg(self) -> np.ndarray:
        rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        return np.bincount(rows, weights=self.weights, minlength=self.n)

    def dense(self) -> np.ndarray:
        a = np.zeros((self.n, self.n))
        rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        np.add.at(a, (rows, self.indices), self.weights)
        return a


def build_graph(data: CFData, user_aspect: np.ndarray, item_pos: np.ndarray, lam: float) -> Graph:
    """user_aspect: (n_users, na) số review nhắc khía cạnh; item_pos: (n_items, na) số lần được khen."""
    nu, ni = data.n_users, data.n_items
    na = user_aspect.shape[1]
    if user_aspect.shape[0] != nu or item_pos.shape != (ni, na):
        raise ValueError("user_aspect / item_pos không khớp số người dùng, sản phẩm của dữ liệu học")
    if (user_aspect < 0).any() or (item_pos < 0).any():
        raise ValueError("trọng số cạnh khía cạnh phải không âm")
    src = [data.train_u.astype(np.int64)]
    dst = [data.train_i.astype(np.int64) + nu]
    w = [np.ones(len(data.train_u))]
    if lam > 0:
        for mat, offset in ((user_aspect, 0), (item_pos, nu)):
            r, a = np.nonzero(mat)
            src.append(r.astype(np.int64) + offset)
            dst.append(a.astype(np.int64) + nu + ni)
            w.append(lam * mat[r, a].astype(float))
    s, d, ww = np.concatenate(src), np.concatenate(dst), np.concatenate(w)
    rows, cols, vals = np.concatenate([s, d]), np.concatenate([d, s]), np.concatenate([ww, ww])
    n = nu + ni + na
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    return Graph(nu, ni, na, np.cumsum(indptr), cols, vals, lam)


def _spmm_numpy(g: Graph, x: np.ndarray) -> np.ndarray:
    out = np.zeros((g.n, x.shape[1]), dtype=x.dtype)
    nz = np.diff(g.indptr) > 0
    if nz.any():
        prod = g.weights[:, None].astype(x.dtype) * x[g.indices]
        out[nz] = np.add.reduceat(prod, g.indptr[:-1][nz], axis=0)
    return out


def pick_backend(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    try:
        import torch

        if torch.cuda.is_available():
            return "torch"
    except ImportError:
        pass
    try:
        import scipy.sparse  # noqa: F401

        return "scipy"
    except ImportError:
        pass
    try:
        import torch  # noqa: F401

        return "torch"
    except ImportError:
        return "numpy"


class PPR:
    """score_fn cho aspectrec.evaluate: trả về điểm PPR của các nút sản phẩm, dạng (B, n_items)."""

    def __init__(self, g: Graph, alpha: float = 0.15, iters: int = 30, backend: str = "auto"):
        self.g, self.alpha, self.iters = g, alpha, iters
        self.backend = pick_backend(backend)
        deg = g.deg
        self.dinv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=float), where=deg > 0)
        if self.backend == "torch":
            import torch

            self.torch = torch
            self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.A = torch.sparse_csr_tensor(torch.as_tensor(g.indptr), torch.as_tensor(g.indices),
                                             torch.as_tensor(g.weights, dtype=torch.float32), (g.n, g.n)).to(self.dev)
            self.dinv_t = torch.as_tensor(self.dinv, dtype=torch.float32, device=self.dev)[:, None]
        elif self.backend == "scipy":
            import scipy.sparse as sp

            self.A = sp.csr_matrix((g.weights.astype(np.float32), g.indices, g.indptr), shape=(g.n, g.n))
        elif self.backend != "numpy":
            raise ValueError(f"backend không hợp lệ: {self.backend}")

    def __call__(self, ub: np.ndarray) -> np.ndarray:
        g, a = self.g, self.alpha
        ub = np.asarray(ub, dtype=np.int64)
        lo, hi = g.n_users, g.n_users + g.n_items
        if self.backend == "torch":
            t = self.torch
            s = t.zeros((g.n, len(ub)), dtype=t.float32, device=self.dev)
            s[t.as_tensor(ub, device=self.dev), t.arange(len(ub), device=self.dev)] = 1.0
            r = s.clone()
            for _ in range(self.iters):
                r = a * s + (1 - a) * (self.A @ (r * self.dinv_t))
            return r[lo:hi].T.contiguous().cpu().numpy()
        s = np.zeros((g.n, len(ub)), dtype=np.float32)
        s[ub, np.arange(len(ub))] = 1.0
        r = s.copy()
        dinv = self.dinv.astype(np.float32)[:, None]
        for _ in range(self.iters):
            x = r * dinv
            ax = self.A @ x if self.backend == "scipy" else _spmm_numpy(g, x)
            r = a * s + (1 - a) * ax
        return np.ascontiguousarray(r[lo:hi].T)
