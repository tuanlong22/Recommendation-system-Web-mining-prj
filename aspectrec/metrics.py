"""Chỉ số theo nhóm sản phẩm (mục 8 của đề xuất).

Xếp hạng luôn trên toàn bộ sản phẩm; khi tính cho nhóm g chỉ giới hạn tập đáp án vào sản phẩm thuộc g.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def per_user(ranked: dict[str, list[str]], truth: dict[str, set[str]], ks=(10, 20, 50, 100)) -> pd.DataFrame:
    """Recall@K, NDCG@10 và thứ hạng của sản phẩm đúng tốt nhất, cho từng người dùng có đáp án."""
    rows = []
    for u, t in truth.items():
        if not t:
            continue
        rec = ranked.get(u, [])
        pos = {it: r for r, it in enumerate(rec)}
        row = {"user_id": u, "n_truth": len(t)}
        for k in ks:
            row[f"recall@{k}"] = len(t.intersection(rec[:k])) / len(t)
        dcg = sum(1 / np.log2(pos[it] + 2) for it in t if it in pos and pos[it] < 10)
        idcg = sum(1 / np.log2(r + 2) for r in range(min(len(t), 10)))
        row["ndcg@10"] = dcg / idcg
        hit = [pos[it] + 1 for it in t if it in pos]
        row["best_rank"] = min(hit) if hit else np.nan  # NaN = ngoài danh sách đã lưu
        rows.append(row)
    return pd.DataFrame(rows)


def by_group(ranked, truth_df: pd.DataFrame, item_group: dict[str, str], ks=(10, 20, 50, 100)) -> pd.DataFrame:
    """truth_df: cột user_id, item_id (tương tác test). Nhóm của sản phẩm chưa có trong train = 'unseen'.

    Trả về bảng dài: group, metric, value, n_users. Nhóm 'all' gồm mọi đáp án.
    """
    t = truth_df.assign(group=truth_df.item_id.map(item_group).fillna("unseen"))
    out = []
    for g, sub in [("all", t)] + [(g, s) for g, s in t.groupby("group")]:
        truth = sub.groupby("user_id").item_id.apply(set).to_dict()
        pu = per_user(ranked, truth, ks)
        if pu.empty:
            continue
        for m in [c for c in pu.columns if c not in ("user_id", "n_truth")]:
            out.append({"group": g, "metric": m, "value": float(pu[m].median() if m == "best_rank" else pu[m].mean()),
                        "n_users": len(pu)})
    return pd.DataFrame(out)


def bootstrap_ci(values: np.ndarray, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Khoảng tin cậy bootstrap theo người dùng cho trung bình. Với hiệu hai mô hình, truyền vào
    hiệu từng người dùng (a_u − b_u) đã căn theo cùng thứ tự người dùng (mục 8.3)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
