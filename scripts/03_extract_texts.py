"""Lấy title + text cho các tương tác trong mẫu (đọc lại file jsonl.gz, chỉ giữ cặp user–item có trong mẫu).

Dùng: python 03_extract_texts.py <review.jsonl.gz> <split_dir>
Ghi <split_dir>/reviews_sample.pkl (user_id, parent_asin, timestamp, split, title, text).
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

src, sd = sys.argv[1], Path(sys.argv[2])
inter = pd.concat([pd.read_pickle(sd / f"interactions_{s}.pkl") for s in ("train", "val", "test")])
key = {(u, i): (t, s) for u, i, t, s in inter[["user_id", "parent_asin", "timestamp", "split"]].itertuples(index=False)}
users = set(inter.user_id)
rows = []
with gzip.open(src, "rt", encoding="utf-8") as f:
    for line in f:
        # lọc nhanh bằng chuỗi trước khi parse JSON
        j = line.find('"user_id": "')
        if j < 0 or line[j + 12:line.find('"', j + 12)] not in users:
            continue
        r = json.loads(line)
        k = (r["user_id"], r["parent_asin"])
        if k in key and key[k][0] == r["timestamp"]:
            rows.append((k[0], k[1], r["timestamp"], key[k][1], r.get("title") or "", r.get("text") or ""))
out = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp", "split", "title", "text"])
out = out.drop_duplicates(["user_id", "parent_asin"])
out.to_pickle(sd / "reviews_sample.pkl")
print(f"Ghi {len(out):,}/{len(inter):,} review có text cho mẫu")
