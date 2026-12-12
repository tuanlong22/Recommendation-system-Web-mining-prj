"""Bước 0: đọc file review (jsonl.gz) một lượt, ghi bảng tương tác nhẹ (không có text).

Lưu bằng pandas pickle vì máy này chặn DLL Parquet/Feather của pyarrow (Application Control).
Dùng: python 01_extract_interactions.py <review.jsonl.gz> <out.pkl>
"""
import gzip
import json
import sys
import time

import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
uid, iid = {}, {}
U, I, R, T, H, V, W = [], [], [], [], [], [], []
n, bad, t0 = 0, 0, time.time()
with gzip.open(src, "rt", encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        u, i, ts = r.get("user_id"), r.get("parent_asin"), r.get("timestamp")
        if u is None or i is None or ts is None:
            bad += 1
            continue
        U.append(uid.setdefault(u, len(uid)))
        I.append(iid.setdefault(i, len(iid)))
        R.append(r.get("rating") or 0)
        T.append(ts)
        H.append(r.get("helpful_vote") or 0)
        V.append(bool(r.get("verified_purchase")))
        W.append(len((r.get("text") or "").split()))
        n += 1
        if n % 2_000_000 == 0:
            print(f"{n:,} dòng, {time.time() - t0:.0f}s", flush=True)

df = pd.DataFrame({
    "u": np.array(U, dtype=np.int32), "i": np.array(I, dtype=np.int32), "rating": np.array(R, dtype=np.float32),
    "timestamp": np.array(T, dtype=np.int64), "helpful_vote": np.array(H, dtype=np.int32),
    "verified": np.array(V, dtype=bool), "text_words": np.array(W, dtype=np.int32),
})
users = pd.Series(list(uid.keys()), name="user_id")
items = pd.Series(list(iid.keys()), name="parent_asin")
pd.to_pickle({"df": df, "users": users, "items": items}, out)
print(f"XONG: {n:,} dòng hợp lệ, {bad} dòng lỗi/thiếu trường, {len(uid):,} user, {len(iid):,} item, {time.time() - t0:.0f}s")
