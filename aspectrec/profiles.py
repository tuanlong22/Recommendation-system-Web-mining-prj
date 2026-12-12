"""Hồ sơ khía cạnh và điểm khớp (mục 5 của đề xuất).

Đầu vào chung là bảng review_aspects (mỗi dòng = một review × một khía cạnh, đã gộp ở mức review),
với các cột review_id, user_id, item_id, aspect, polarity. Chỉ đưa vào review train.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .aspects import ASPECT_KEYS


def user_profile(review_aspects: pd.DataFrame, n_reviews: pd.Series) -> pd.DataFrame:
    """w_u(a) = tf·idf chuẩn hóa tổng 1 (mục 5.1). Đo mức quan tâm, không phân biệt khen/chê.

    n_reviews: số review train của mỗi người dùng (index = user_id), kể cả review không nhắc khía cạnh.
    """
    ra = review_aspects.drop_duplicates(["review_id", "aspect"])
    cnt = ra.groupby(["user_id", "aspect"]).size().unstack(fill_value=0).reindex(columns=ASPECT_KEYS, fill_value=0)
    tf = cnt.div(n_reviews.reindex(cnt.index), axis=0)
    df_a = (cnt > 0).sum()
    idf = np.log(len(n_reviews) / df_a.where(df_a > 0)).fillna(0.0)
    w = tf * idf
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).dropna(how="all").fillna(0.0)
    out = w.stack().rename("w").reset_index()
    out.columns = ["user_id", "aspect", "w"]
    return out[out.w > 0].reset_index(drop=True)


def item_profile(review_aspects: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """s_i(a) = (n⁺ − n⁻) / (n⁺ + n⁻ + n⁰ + k) (mục 5.2)."""
    ra = review_aspects.drop_duplicates(["review_id", "aspect"])
    c = (ra.groupby(["item_id", "aspect"]).polarity.value_counts().unstack(fill_value=0)
         .reindex(columns=["positive", "negative", "neutral"], fill_value=0))
    out = pd.DataFrame({"n_pos": c.positive.astype(int), "n_neg": c.negative.astype(int),
                        "n_neu": c.neutral.astype(int)}).reset_index()
    out["s"] = (out.n_pos - out.n_neg) / (out.n_pos + out.n_neg + out.n_neu + k)
    return out


def quality_prior(item_prof: pd.DataFrame) -> pd.Series:
    """Q(i) = trung bình s_i(a) trên mọi khía cạnh, khía cạnh thiếu tính là 0 (mục 5.4)."""
    return item_prof.groupby("item_id").s.sum() / len(ASPECT_KEYS)


def to_matrix(profile: pd.DataFrame, key: str, value: str, index: list | pd.Index) -> np.ndarray:
    """Chuyển hồ sơ dạng dài sang ma trận (len(index) × số khía cạnh), thiếu = 0."""
    m = profile.pivot_table(index=key, columns="aspect", values=value, aggfunc="sum")
    return m.reindex(index=index, columns=list(ASPECT_KEYS)).fillna(0.0).to_numpy()


def aspect_match(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    """S_Aspect = W · Sᵀ (mục 5.3). Thiếu hồ sơ -> hàng/cột 0 -> điểm 0 (trung tính)."""
    return W @ S.T
