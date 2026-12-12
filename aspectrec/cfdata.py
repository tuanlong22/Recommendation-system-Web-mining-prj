"""Dữ liệu cho mô hình lọc cộng tác (mục 3.3–3.5, 7.1 của đề xuất). Chỉ dùng numpy và pandas.

Hai giai đoạn:
- stage="val":  học trên train, chấm trên validation (chọn siêu tham số).
- stage="test": học trên train + validation, chấm trên test (chỉ chạy một lần khi đã chốt cấu hình).
- stage="test2": học trên train + validation + test (đến 31/3/2023), chấm trên tháng 4/2023
  (thí nghiệm 2, docs/KE_HOACH_THI_NGHIEM_2.md). Cần interactions_test2 do scripts/15_make_test2.py tạo.

Chỉ số của sản phẩm được đánh trên dữ liệu học. Nhóm độ thưa đếm trên dữ liệu học:
thưa = 1–5 tương tác, dày = > 5; sản phẩm chưa có trong dữ liệu học thuộc nhóm "unseen".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SPARSE_MAX = 5
COLS = ["user_id", "parent_asin", "timestamp"]
EXPORT_COLS = COLS + ["rating"]  # rating chỉ dùng cho bảng history của demo
SPLITS = ("train", "val", "test")
OPTIONAL_SPLITS = ("test2",)
STAGES = ("val", "test", "test2")


def read_split(split_dir: str | Path, name: str) -> pd.DataFrame:
    """Đọc interactions_<name> từ .csv.gz (dùng trên Colab) hoặc .pkl (máy đã chia dữ liệu)."""
    d = Path(split_dir)
    csv = d / f"interactions_{name}.csv.gz"
    if csv.exists():
        return pd.read_csv(csv, dtype={"user_id": str, "parent_asin": str, "timestamp": "int64"})
    df = pd.read_pickle(d / f"interactions_{name}.pkl")
    return df[[c for c in EXPORT_COLS if c in df.columns]]


def select_window(df: pd.DataFrame, window_users, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Tương tác trong [start_ms, end_ms) của người dùng thuộc window_users (dựng test 2, scripts/15).

    df: user_id, parent_asin, timestamp (ms), ... của toàn bộ dữ liệu. Khử trùng lặp (người dùng, sản phẩm)
    trên toàn bộ dữ liệu, giữ lần sớm nhất, giống scripts/02: cặp đã có trước cửa sổ thì bỏ.
    """
    d = df.dropna(subset=["user_id", "parent_asin", "timestamp"])
    d = d.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"], keep="first")
    d = d[(d.timestamp >= start_ms) & (d.timestamp < end_ms)]
    return d[d.user_id.isin(set(window_users))].reset_index(drop=True)


def export_csv(split_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    """Ghi interactions_{train,val,test}.csv.gz (và test2 nếu có) để mang lên Colab.

    Không mang .pkl lên Colab: pickle của pandas 3 có thể không đọc được bằng pandas 2.
    """
    out = Path(out_dir or split_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    d = Path(split_dir)
    names = list(SPLITS) + [n for n in OPTIONAL_SPLITS
                            if (d / f"interactions_{n}.pkl").exists() or (d / f"interactions_{n}.csv.gz").exists()]
    for name in names:
        p = out / f"interactions_{name}.csv.gz"
        df = read_split(split_dir, name)
        df[[c for c in EXPORT_COLS if c in df.columns]].to_csv(p, index=False)
        paths.append(p)
    return paths


@dataclass
class CFData:
    stage: str
    users: np.ndarray            # user_id theo chỉ số
    items: np.ndarray            # parent_asin theo chỉ số
    train_u: np.ndarray          # cặp (người dùng, sản phẩm) duy nhất trong dữ liệu học
    train_i: np.ndarray
    seen_indptr: np.ndarray      # CSR: sản phẩm người dùng u đã tương tác = seen_idx[indptr[u]:indptr[u+1]]
    seen_idx: np.ndarray
    item_cnt: np.ndarray         # số tương tác của sản phẩm trong dữ liệu học
    item_group: np.ndarray       # "sparse" / "dense"
    truth: pd.DataFrame          # u, item_id, i (-1 nếu unseen), group
    eval_users: np.ndarray       # người dùng có ít nhất một đáp án
    cutoff: int                  # timestamp nhỏ nhất của tập đánh giá
    info: dict = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def seen(self, u: int) -> np.ndarray:
        return self.seen_idx[self.seen_indptr[u]:self.seen_indptr[u + 1]]


def build(learn: pd.DataFrame, target: pd.DataFrame, stage: str) -> CFData:
    learn, target = learn[COLS], target[COLS]
    cutoff = int(target.timestamp.min())
    if int(learn.timestamp.max()) >= cutoff:
        raise ValueError("Rò rỉ dữ liệu: dữ liệu học có tương tác không sớm hơn tập đánh giá")
    users = np.array(sorted(learn.user_id.unique()))
    items = np.array(sorted(learn.parent_asin.unique()))
    uix = pd.Index(users)
    iix = pd.Index(items)
    lu = uix.get_indexer(learn.user_id)
    li = iix.get_indexer(learn.parent_asin)
    item_cnt = np.bincount(li, minlength=len(items))
    group = np.where(item_cnt <= SPARSE_MAX, "sparse", "dense")

    pairs = np.unique(lu.astype(np.int64) * len(items) + li)
    tu, ti = (pairs // len(items)).astype(np.int32), (pairs % len(items)).astype(np.int32)
    indptr = np.zeros(len(users) + 1, dtype=np.int64)
    np.add.at(indptr, tu + 1, 1)
    indptr = np.cumsum(indptr)  # pairs đã sắp theo u rồi đến i

    t = target.assign(u=uix.get_indexer(target.user_id), i=iix.get_indexer(target.parent_asin))
    n_new_users = int(t.loc[t.u < 0, "user_id"].nunique())
    t = t[t.u >= 0].drop_duplicates(["u", "parent_asin"])
    key = t.u.to_numpy(np.int64) * len(items) + t.i.to_numpy(np.int64)
    repeat = (t.i.to_numpy() >= 0) & np.isin(key, pairs)
    t = t[~repeat]
    t = t.assign(group=np.where(t.i >= 0, group[t.i.clip(lower=0)], "unseen"))
    truth = t.rename(columns={"parent_asin": "item_id"})[["u", "item_id", "i", "group"]].reset_index(drop=True)
    info = {
        "n_learn_rows": len(learn), "n_learn_pairs": len(pairs), "n_users": len(users), "n_items": len(items),
        "n_target_rows": len(target), "n_new_users_skipped": n_new_users, "n_repeat_pairs_dropped": int(repeat.sum()),
        "n_eval_users": int(truth.u.nunique()), "pct_sparse_items": float((group == "sparse").mean()),
        "truth_by_group": truth.group.value_counts().to_dict(),
        "users_by_group": truth.groupby("group").u.nunique().to_dict(),
    }
    return CFData(stage, users, items, tu, ti, indptr, ti.copy(), item_cnt, group, truth,
                  np.sort(truth.u.unique()).astype(np.int32), cutoff, info)


def load(split_dir: str | Path, stage: str = "val") -> CFData:
    tr = read_split(split_dir, "train")
    va = read_split(split_dir, "val")
    if stage == "val":
        return build(tr, va, "val")
    te = read_split(split_dir, "test")
    if stage == "test":
        return build(pd.concat([tr, va], ignore_index=True), te, "test")
    if stage == "test2":
        return build(pd.concat([tr, va, te], ignore_index=True), read_split(split_dir, "test2"), "test2")
    raise ValueError(f"stage phải là một trong {STAGES}, nhận {stage!r}")
