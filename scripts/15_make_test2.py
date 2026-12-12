"""Dựng tập test 2 (tháng 4/2023) cho thí nghiệm 2 (docs/KE_HOACH_THI_NGHIEM_2.md, việc R01).

Dùng: python scripts/15_make_test2.py data/interim/interactions_all.pkl data/w18_all_end0331
        [--start 2023-04-01] [--end 2023-05-01]

Cách lọc giữ đúng như đợt 1 (scripts/02_preprocess_split.py):
- bỏ dòng thiếu user_id, parent_asin, timestamp;
- khử trùng lặp (người dùng, sản phẩm) trên TOÀN BỘ dữ liệu, giữ lần đầu: cặp đã có trước tháng 4 thì bỏ;
- chỉ giữ người dùng thuộc cửa sổ của đợt 1 (có trong interactions_{train,val,test}).
Cặp đã mua trong dữ liệu học và sản phẩm chưa từng xuất hiện được cfdata.build xử lý như đợt 1.

Đầu ra trong thư mục chia dữ liệu: interactions_test2.pkl (cùng cột với các tập khác, split = "test2")
và stats_test2.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aspectrec import cfdata  # noqa: E402


def select_window(df: pd.DataFrame, window_users, start_ms: int, end_ms: int) -> pd.DataFrame:
    """df: user_id, parent_asin, timestamp (ms), ... của toàn bộ dữ liệu.

    Trả về tương tác trong [start_ms, end_ms) của người dùng thuộc window_users, sau khi khử trùng lặp
    (người dùng, sản phẩm) trên toàn bộ dữ liệu, giữ lần sớm nhất.
    """
    d = df.dropna(subset=["user_id", "parent_asin", "timestamp"])
    d = d.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"], keep="first")
    d = d[(d.timestamp >= start_ms) & (d.timestamp < end_ms)]
    return d[d.user_id.isin(set(window_users))].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="data/interim/interactions_all.pkl (scripts/01)")
    ap.add_argument("split_dir")
    ap.add_argument("--start", default="2023-04-01")
    ap.add_argument("--end", default="2023-05-01")
    a = ap.parse_args()
    sd = Path(a.split_dir)
    start_ms = int(pd.Timestamp(a.start).value // 1_000_000)
    end_ms = int(pd.Timestamp(a.end).value // 1_000_000)

    parts = {n: pd.read_pickle(sd / f"interactions_{n}.pkl") for n in cfdata.SPLITS}
    last = max(int(p.timestamp.max()) for p in parts.values())
    if last >= start_ms:
        sys.exit(f"Dữ liệu đợt 1 có tương tác sau {a.start}: mốc test 2 phải sau toàn bộ train/val/test")
    window_users = pd.concat([p.user_id for p in parts.values()]).unique()
    cols = list(parts["test"].columns)

    obj = pd.read_pickle(a.src)
    raw = obj["df"]
    users, items = np.asarray(obj["users"]), np.asarray(obj["items"])
    raw = raw.assign(user_id=users[raw.u.to_numpy()], parent_asin=items[raw.i.to_numpy()]).drop(columns=["u", "i"])
    print(f"Toàn bộ dữ liệu: {len(raw):,} dòng; người dùng trong cửa sổ đợt 1: {len(window_users):,}", flush=True)

    t2 = select_window(raw, window_users, start_ms, end_ms)
    t2["split"] = "test2"
    t2 = t2[[c for c in cols if c in t2.columns]]
    t2.to_pickle(sd / "interactions_test2.pkl")

    data = cfdata.load(sd, "test2")
    stats = {"start": a.start, "end": a.end, "rows": len(t2), "users": int(t2.user_id.nunique()), **data.info}
    (sd / "stats_test2.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=int),
                                        encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=int))
    print(f"Đã ghi {sd / 'interactions_test2.pkl'}")


if __name__ == "__main__":
    main()
