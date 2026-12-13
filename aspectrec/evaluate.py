"""Chấm xếp hạng trên toàn bộ sản phẩm, theo nhóm độ thưa (mục 8.1–8.2 của đề xuất).

Mô hình chỉ cần một hàm score_fn(chỉ số người dùng) -> mảng (B, n_items). Dùng chung cho
Popularity, BPR-MF, LightGCN, PPR và điểm gộp, nên mọi cấu hình được chấm cùng một cách.

Thứ hạng của sản phẩm đúng i với người dùng u:
    1 + #{j chưa tương tác: s_j > s_i} + #{j chưa tương tác: s_j = s_i và j < i}
Hòa điểm được phá theo chỉ số sản phẩm, nên kết quả tất định. Sản phẩm người dùng đã tương tác
trong dữ liệu học bị loại khỏi xếp hạng. Sản phẩm "unseen" không có điểm nên không bao giờ trúng.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from aspectrec.cfdata import CFData

KS = (10, 20, 50, 100)
GROUPS = ("all", "sparse", "dense", "unseen")


def rank_truth(scores: np.ndarray, truth_items: np.ndarray) -> np.ndarray:
    """Thứ hạng (từ 1) của từng sản phẩm đúng trong một hàng điểm đã che sản phẩm đã tương tác."""
    out = np.empty(len(truth_items), dtype=np.float64)
    for k, i in enumerate(truth_items):
        t = scores[i]
        out[k] = np.count_nonzero(scores > t) + np.count_nonzero(scores[:i] == t) + 1
    return out


class _Ranker:
    """Ghi thứ hạng của các đáp án theo từng lô người dùng."""

    def __init__(self, data: CFData):
        self.data = data
        known = data.truth[data.truth.i >= 0]
        pos = known.index.to_numpy()  # truth có RangeIndex: nhãn = vị trí trong bảng gốc
        self.by_user = {u: pos[p] for u, p in known.groupby("u").indices.items()}
        self.truth_i = data.truth.i.to_numpy()

    def new_rank(self) -> np.ndarray:
        return np.full(len(self.data.truth), np.inf)

    def check(self, sc: np.ndarray, ub: np.ndarray) -> None:
        if sc.shape != (len(ub), self.data.n_items):
            raise ValueError(f"điểm phải có dạng {(len(ub), self.data.n_items)}, nhận {sc.shape}")
        if not np.isfinite(sc).all():
            raise ValueError("điểm có NaN hoặc inf")

    def rank_batch(self, sc: np.ndarray, ub: np.ndarray, out: np.ndarray) -> None:
        """sc: mảng (B, n_items) C-order, sẽ bị ghi đè -inf ở sản phẩm đã tương tác."""
        for b, u in enumerate(ub):
            rows = self.by_user.get(u)
            if rows is None:
                continue
            row = sc[b]
            row[self.data.seen(u)] = -np.inf
            out[rows] = rank_truth(row, self.truth_i[rows])


def _users(data: CFData, users) -> np.ndarray:
    return data.eval_users if users is None else np.asarray(users)


def ranks(score_fn: Callable[[np.ndarray], np.ndarray], data: CFData, batch: int = 512, users=None) -> pd.DataFrame:
    """Trả về bảng truth kèm cột rank (inf nếu sản phẩm unseen hoặc người dùng không được chấm)."""
    rk = _Ranker(data)
    rank = rk.new_rank()
    users = _users(data, users)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        sc = np.array(score_fn(ub), dtype=np.float32, copy=True, order="C")
        rk.check(sc, ub)
        rk.rank_batch(sc, ub, rank)
    return _subset(data.truth.assign(rank=rank), users)


def _subset(ranked: pd.DataFrame, users: np.ndarray) -> pd.DataFrame:
    return ranked[ranked.u.isin(users)].reset_index(drop=True)


def zscore_rows32(M: np.ndarray) -> np.ndarray:
    """z-score theo hàng (trên toàn bộ sản phẩm), float32. Hàng hằng số -> 0 (không đóng góp)."""
    M = np.asarray(M, dtype=np.float32)
    mu = M.mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    sd = M.std(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    ok = sd > 0
    return np.where(ok, (M - mu) / np.where(ok, sd, 1), 0).astype(np.float32)


def _on(x) -> bool:
    """Trọng số có đóng góp không. Trọng số là số, hoặc mảng theo chỉ số người dùng (β thích ứng)."""
    return bool(np.any(x)) if isinstance(x, np.ndarray) else bool(x)


def grid(components: dict[str, Callable[[np.ndarray], np.ndarray]], combos: dict[str, dict[str, float]],
         data: CFData, batch: int = 512, users=None, log=None) -> dict[str, pd.DataFrame]:
    """Chấm nhiều tổ hợp Score = Σ w·z(thành phần) cùng lúc (mục 7.2).

    Mỗi thành phần chỉ được tính và chuẩn hóa z một lần cho mỗi lô người dùng, rồi dùng chung cho mọi tổ hợp.
    combos: {tên tổ hợp: {tên thành phần: trọng số}}; trọng số là số, hoặc mảng float theo chỉ số người dùng
    (mỗi người một trọng số, dùng cho β thích ứng). Trả về {tên tổ hợp: bảng truth kèm rank}.
    """
    need = sorted({c for w in combos.values() for c, x in w.items() if _on(x)})
    missing = set(need) - set(components)
    if missing:
        raise KeyError(f"thiếu thành phần: {sorted(missing)}")
    rk = _Ranker(data)
    out = {name: rk.new_rank() for name in combos}
    users = _users(data, users)
    t0 = time.time()
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        z = {}
        for c in need:
            sc = np.asarray(components[c](ub))
            rk.check(sc, ub)
            z[c] = zscore_rows32(sc)
        for name, w in combos.items():
            fused = np.zeros((len(ub), data.n_items), dtype=np.float32)
            for c, x in w.items():
                if isinstance(x, np.ndarray):
                    fused += np.asarray(x, dtype=np.float32)[ub][:, None] * z[c]
                elif x:
                    fused += np.float32(x) * z[c]
            rk.rank_batch(fused, ub, out[name])
        if log:
            log(f"  {min(s + batch, len(users)):,}/{len(users):,} người dùng · {time.time() - t0:.0f}s")
    return {name: _subset(data.truth.assign(rank=r), users) for name, r in out.items()}


def per_user(ranked: pd.DataFrame, ks=KS) -> pd.DataFrame:
    """Chỉ số theo từng (người dùng, nhóm). Nhóm "all" gồm mọi đáp án của người dùng."""
    r = pd.concat([ranked.assign(group="all"), ranked], ignore_index=True)
    rk = r["rank"].to_numpy()
    cols = {f"hit@{k}": (rk <= k).astype(float) for k in sorted(set(ks) | {10})}
    cols["dcg@10"] = np.where(rk <= 10, 1 / np.log2(np.minimum(rk, 1e9) + 1), 0.0)
    r = r.assign(**cols)
    g = r.groupby(["u", "group"])
    out = g[[f"hit@{k}" for k in ks]].sum()
    out.columns = [f"recall@{k}" for k in ks]
    n = g.size().rename("n_truth")
    out = out.div(n, axis=0)
    idcg_table = np.cumsum(1 / np.log2(np.arange(1, 11) + 1))
    idcg = idcg_table[np.minimum(n.to_numpy(), 10) - 1]
    out["ndcg@10"] = g["dcg@10"].sum().to_numpy() / idcg
    out["hits@10"] = g["hit@10"].sum().to_numpy()
    best = g["rank"].min()
    out["best_rank"] = best.where(np.isfinite(best))
    return out.join(n).reset_index()


def summarize(pu: pd.DataFrame, ks=KS) -> pd.DataFrame:
    """Trung bình theo nhóm; best_rank lấy trung vị; hits@10 là tổng số lượt trúng tuyệt đối."""
    metrics = [f"recall@{k}" for k in ks] + ["ndcg@10"]
    g = pu.groupby("group")
    s = g[metrics].mean()
    s["median_best_rank"] = g["best_rank"].median()
    s["hits@10"] = g["hits@10"].sum().astype(int)
    s["n_users"] = g.size()
    s["n_truth"] = g["n_truth"].sum()
    return s.reindex([x for x in GROUPS if x in s.index]).reset_index()


def evaluate(score_fn, data: CFData, batch: int = 512, ks=KS, users=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bảng tóm tắt theo nhóm, bảng theo người dùng). Bảng theo người dùng dùng cho bootstrap (mục 8.3)."""
    return finish(ranks(score_fn, data, batch, users), data, ks)


def finish(ranked: pd.DataFrame, data: CFData, ks=KS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Từ bảng truth kèm rank ra (tóm tắt theo nhóm, bảng theo người dùng)."""
    pu = per_user(ranked, ks)
    pu.insert(0, "user_id", data.users[pu.u.to_numpy()])
    return summarize(pu, ks), pu


def popularity_scores(data: CFData) -> Callable[[np.ndarray], np.ndarray]:
    """B1: số tương tác trong dữ liệu học, cùng một danh sách cho mọi người dùng."""
    cnt = data.item_cnt.astype(np.float32)
    return lambda ub: np.broadcast_to(cnt, (len(ub), len(cnt)))


def top_n(score_fn, data: CFData, users: np.ndarray, n: int = 10, batch: int = 512) -> np.ndarray:
    """Top-n chỉ số sản phẩm cho từng người dùng (đã loại sản phẩm đã tương tác), cùng quy tắc hòa điểm."""
    out = np.empty((len(users), n), dtype=np.int64)
    idx = np.arange(data.n_items)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        sc = np.array(score_fn(ub), dtype=np.float64, copy=True, order="C")
        for b, u in enumerate(ub):
            sc[b, data.seen(u)] = -np.inf
            out[s + b] = np.lexsort((idx, -sc[b]))[:n]
    return out
