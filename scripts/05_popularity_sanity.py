"""Kiểm tra nhanh độ lớn metric: Popularity trên validation, theo nhóm thưa/dày (giao thức mục 8.2).

Dùng: python 05_popularity_sanity.py <split_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sd = Path(sys.argv[1])
tr = pd.read_pickle(sd / "interactions_train.pkl")
va = pd.read_pickle(sd / "interactions_val.pkl")
cnt = tr.groupby("parent_asin").size().sort_values(ascending=False)
seen = tr.groupby("user_id").parent_asin.agg(set)
va = va[va.user_id.isin(seen.index)].copy()
va["cnt"] = va.parent_asin.map(cnt).fillna(0)
va["group"] = np.select([va.cnt == 0, va.cnt <= 5], ["unseen", "sparse"], "dense")
top = list(cnt.index[:200])
disc = 1 / np.log2(np.arange(2, 12))

res = {g: {"r10": [], "r20": [], "ndcg10": []} for g in ("all", "sparse", "dense")}
for u, grp in va.groupby("user_id"):
    rec = [i for i in top if i not in seen[u]][:20]
    for g in ("all", "sparse", "dense"):
        T = set(grp.parent_asin) if g == "all" else set(grp.loc[grp.group == g, "parent_asin"])
        if not T:
            continue
        hits = [i in T for i in rec]
        res[g]["r10"].append(sum(hits[:10]) / len(T))
        res[g]["r20"].append(sum(hits) / len(T))
        idcg = disc[:min(len(T), 10)].sum()
        res[g]["ndcg10"].append(float(np.dot(hits[:10], disc)) / idcg)
for g, r in res.items():
    print(f"Popularity | {g:>6}: |U_g|={len(r['r10']):>6,}  Recall@10={np.mean(r['r10']):.4f}  "
          f"Recall@20={np.mean(r['r20']):.4f}  NDCG@10={np.mean(r['ndcg10']):.4f}")
