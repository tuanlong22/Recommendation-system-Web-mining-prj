"""Đầu vào khía cạnh cho từng giai đoạn đánh giá (mục 3.3, 5, 6.1 của đề xuất).

Giai đoạn "val" dựng hồ sơ từ review train; giai đoạn "test" dựng lại từ review train + validation.
Phần Opinion Mining chạy trên máy (scripts/12_prepare_colab.py); trên Colab chỉ cần đọc hai bảng gọn:

  user_aspect.csv.gz  user_id, aspect, w (w_u(a), mục 5.1), n_mention (số review nhắc a, cạnh đồ thị)
  item_aspect.csv.gz  item_id, aspect, n_pos, n_neg, n_neu (đếm theo review; s_i(a) và n⁺ tính từ đây)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aspectrec import profiles
from aspectrec.aspects import ASPECT_KEYS
from aspectrec.cfdata import CFData


def aspect_tables(review_aspects: pd.DataFrame, n_reviews: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """review_aspects: review × khía cạnh của dữ liệu học. n_reviews: số review học của mỗi người dùng."""
    ra = review_aspects.drop_duplicates(["review_id", "aspect"])
    w = profiles.user_profile(ra, n_reviews)
    cnt = ra.groupby(["user_id", "aspect"]).size().rename("n_mention").reset_index()
    ua = cnt.merge(w, on=["user_id", "aspect"], how="left").fillna({"w": 0.0})
    ia = profiles.item_profile(ra, k=0).drop(columns="s")
    return ua[["user_id", "aspect", "w", "n_mention"]], ia[["item_id", "aspect", "n_pos", "n_neg", "n_neu"]]


@dataclass
class AspectInputs:
    W: np.ndarray      # (n_users, |A|) w_u(a)
    UA: np.ndarray     # (n_users, |A|) số review nhắc khía cạnh
    NPOS: np.ndarray   # (n_items, |A|)
    NNEG: np.ndarray
    NNEU: np.ndarray

    def S(self, k: float) -> np.ndarray:
        """s_i(a) = (n⁺ − n⁻) / (n⁺ + n⁻ + n⁰ + k) (mục 5.2); sản phẩm không có hồ sơ -> 0."""
        return (self.NPOS - self.NNEG) / (self.NPOS + self.NNEG + self.NNEU + k)

    def Q(self, k: float) -> np.ndarray:
        """Q(i) = trung bình s_i(a) trên mọi khía cạnh (mục 5.4)."""
        return self.S(k).mean(axis=1)


def load(stage_dir: str | Path, data: CFData) -> AspectInputs:
    d = Path(stage_dir)
    ua = pd.read_csv(d / "user_aspect.csv.gz", dtype={"user_id": str})
    ia = pd.read_csv(d / "item_aspect.csv.gz", dtype={"item_id": str})
    if not set(ua.aspect) <= set(ASPECT_KEYS) or not set(ia.aspect) <= set(ASPECT_KEYS):
        raise ValueError("bảng khía cạnh có khía cạnh lạ: dữ liệu và mã nguồn khác phiên bản taxonomy?")
    users, items = pd.Index(data.users), pd.Index(data.items)
    extra_u = set(ua.user_id) - set(users)
    extra_i = set(ia.item_id) - set(items)
    if extra_u or extra_i:
        raise ValueError(f"hồ sơ có {len(extra_u)} người dùng, {len(extra_i)} sản phẩm không thuộc dữ liệu học "
                         f"của giai đoạn {data.stage}: sai thư mục stage_*?")
    m = lambda df, key, col, idx: profiles.to_matrix(df, key, col, idx)  # noqa: E731
    return AspectInputs(m(ua, "user_id", "w", users), m(ua, "user_id", "n_mention", users),
                        m(ia, "item_id", "n_pos", items), m(ia, "item_id", "n_neg", items),
                        m(ia, "item_id", "n_neu", items))
