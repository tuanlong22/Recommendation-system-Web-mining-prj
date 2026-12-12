"""Phép thử bỏ từng khía cạnh: mỗi khía cạnh mới (v2.2) có làm hồ sơ và S_Aspect tốt hơn không?

Đọc opinion/review_aspects.pkl (từ script 07), bỏ một nhóm khía cạnh, dựng lại hồ sơ rồi đo trên validation:
độ phủ hồ sơ sản phẩm thưa, tỷ lệ cặp đúng có S_Aspect ≠ 0, AUC của S_Aspect và Q(i) (cùng mẫu âm với script 07).

Dùng: python scripts/07b_aspect_ablation.py data/w18_all_end0331
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aspectrec import profiles  # noqa: E402

NEW = ["install", "protection", "grip"]
VARIANTS = {"8 gốc": NEW, "8 + install": ["protection", "grip"], "8 + protection": ["install", "grip"],
            "8 + grip": ["install", "protection"], "11 (bỏ install)": ["install"],
            "11 (bỏ protection)": ["protection"], "11 (bỏ grip)": ["grip"], "11 khía cạnh": []}


def auc(a, b):
    return float((a > b).mean() + 0.5 * (a == b).mean())


def main():
    sd = Path(sys.argv[1])
    ra_all = pd.read_pickle(sd / "opinion" / "review_aspects.pkl")
    rv = pd.read_pickle(sd / "reviews_sample.pkl")
    n_rev_user = rv[rv.split == "train"].groupby("user_id").size()
    tr = pd.read_pickle(sd / "interactions_train.pkl")
    val = pd.read_pickle(sd / "interactions_val.pkl")
    cnt = tr.groupby("parent_asin").size()
    vw = val[val.user_id.isin(set(tr.user_id))].copy()
    vw["cnt"] = vw.parent_asin.map(cnt).fillna(0)
    rng = np.random.default_rng(0)  # cùng thứ tự lấy mẫu âm như script 07
    groups = {"sparse": (cnt <= 5, (vw.cnt >= 1) & (vw.cnt <= 5)), "dense": (cnt > 5, vw.cnt > 5)}
    negs = {g: rng.choice(cnt[pm].index.to_numpy(), size=int(vm.sum())) for g, (pm, vm) in groups.items()}
    ipos = pd.Series(np.arange(len(cnt)), index=cnt.index)

    rows = []
    for name, drop in VARIANTS.items():
        ra = ra_all[~ra_all.aspect.isin(drop)]
        aspects = [a for a in profiles.ASPECT_KEYS if a not in drop]
        up = profiles.user_profile(ra, n_rev_user)
        users = pd.Index(sorted(set(up.user_id) | set(vw.user_id)))
        upos = pd.Series(np.arange(len(users)), index=users)
        W = profiles.to_matrix(up, "user_id", "w", users)
        for k in (1, 3):
            ip = profiles.item_profile(ra, k=k)
            S = profiles.to_matrix(ip, "item_id", "s", cnt.index)
            Q = S.sum(axis=1) / len(aspects)
            row = {"biến thể": name, "k": k, "số KC": len(aspects)}
            for g, (pm, vm) in groups.items():
                sub = vw[vm]
                u = upos[sub.user_id].to_numpy()
                ip_, in_ = ipos[sub.parent_asin].to_numpy(), ipos[negs[g]].to_numpy()
                sp, sn = (W[u] * S[ip_]).sum(axis=1), (W[u] * S[in_]).sum(axis=1)
                pool = cnt[pm].index
                row[f"{g}: hồ sơ SP"] = float((np.abs(S[ipos[pool].to_numpy()]) > 0).any(axis=1).mean())
                row[f"{g}: S≠0"] = float((sp != 0).mean())
                row[f"{g}: AUC S"] = auc(sp, sn)
                row[f"{g}: AUC Q"] = auc(Q[ip_], Q[in_])
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(sd / "opinion" / "aspect_ablation.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
