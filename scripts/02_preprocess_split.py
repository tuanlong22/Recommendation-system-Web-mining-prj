"""Mục 3.2–3.4 của đề xuất: làm sạch, cắt cửa sổ, lọc người dùng, lấy mẫu, chia theo thời gian, nhóm độ thưa.

Dùng: python 02_preprocess_split.py <interactions_all.parquet> <out_dir> [--window-months 18] [--min-user 5]
        [--n-users 15000] [--seed 42]
In ra báo cáo kiểm tra dữ liệu và ghi interactions_{train,val,test}.parquet + stats.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("out_dir")
p.add_argument("--window-months", type=int, default=18)
p.add_argument("--min-user", type=int, default=5)
p.add_argument("--n-users", type=int, default=15000)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--end-date", default=None, help="Cắt dữ liệu tại ngày này (YYYY-MM-DD), bỏ phần đuôi bị thu thập thiếu")
p.add_argument("--quick", action="store_true", help="Bỏ qua phần thống kê toàn bộ và bảng cửa sổ")
a = p.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
S = {}  # stats


def h(title):
    print(f"\n=== {title} ===")


def q(s, qs=(0.25, 0.5, 0.75, 0.9, 0.99)):
    return {f"p{int(x * 100)}": float(s.quantile(x)) for x in qs}


# ---------- 1. Làm sạch ----------
obj = pd.read_pickle(a.src)
df = obj["df"].rename(columns={"u": "user_id", "i": "parent_asin"})  # id dạng số nguyên, ánh xạ lại chuỗi khi ghi
h("Toàn bộ file review")
S["raw_rows"] = len(df)
df = df.dropna(subset=["user_id", "parent_asin", "timestamp"])
S["after_dropna"] = len(df)
df = df.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"], keep="first")
S["after_dedup"] = len(df)
df["dt"] = pd.to_datetime(df["timestamp"], unit="ms")
if a.end_date:
    df = df[df.dt < pd.Timestamp(a.end_date)]
    print(f"Cắt tại {a.end_date}: còn {len(df):,} tương tác")
print(f"Dòng gốc {S['raw_rows']:,} -> sau dropna {S['after_dropna']:,} -> sau dedup (user,item) {S['after_dedup']:,}")
print(f"Người dùng {df.user_id.nunique():,}, sản phẩm {df.parent_asin.nunique():,}")
print(f"Khoảng thời gian: {df.dt.min()} -> {df.dt.max()}")
by_year = df.groupby(df.dt.dt.year).size()
print("Số tương tác theo năm (6 năm cuối):", by_year.tail(6).to_dict())
S["by_year"] = {int(k): int(v) for k, v in by_year.items()}
by_month = df[df.dt >= df.dt.max() - pd.DateOffset(months=30)].groupby(df.dt.dt.to_period("M")).size()
print("Số tương tác theo tháng (30 tháng cuối):", {str(k): int(v) for k, v in by_month.items()})
S["by_month_last30"] = {str(k): int(v) for k, v in by_month.items()}

# ---------- 2. Thử nhiều cửa sổ để xem số người dùng đạt ngưỡng ----------
h(f"Số người dùng có >= {a.min_user} tương tác theo cửa sổ thời gian")
tmax = df.dt.max()
S["window_options"] = {}
for m in (() if a.quick else (12, 18, 24, 36, 60, None)):
    w = df if m is None else df[df.dt >= tmax - pd.DateOffset(months=m)]
    uc = w.groupby("user_id").size()
    keep = uc[uc >= a.min_user]
    n_int = int(keep.sum())
    S["window_options"][str(m or "all")] = {"interactions": len(w), "users_ge_min": len(keep),
                                             "interactions_of_kept_users": n_int}
    print(f"  {('toàn bộ' if m is None else f'{m} tháng'):>9}: {len(w):>11,} tương tác, "
          f"{len(keep):>9,} người dùng >= {a.min_user}, {n_int:>10,} tương tác của họ")

# ---------- 3. Cửa sổ đã chọn + lọc người dùng ----------
win = df[df.dt >= tmax - pd.DateOffset(months=a.window_months)].copy()
uc = win.groupby("user_id").size()
eligible = uc[uc >= a.min_user].index
win_f = win[win.user_id.isin(eligible)]

# ---------- 4. Lấy mẫu người dùng ----------
rng = np.random.default_rng(a.seed)
n_s = min(a.n_users, len(eligible))
sampled = pd.Index(rng.choice(np.sort(eligible.to_numpy()), size=n_s, replace=False))
d = win_f[win_f.user_id.isin(sampled)].sort_values("timestamp", kind="stable").reset_index(drop=True)
h(f"Mẫu: cửa sổ {a.window_months} tháng, user >= {a.min_user}, lấy {n_s:,}/{len(eligible):,} người dùng (seed {a.seed})")
nu, ni, nr = d.user_id.nunique(), d.parent_asin.nunique(), len(d)
print(f"Người dùng {nu:,}, sản phẩm {ni:,}, tương tác {nr:,}, mật độ {nr / (nu * ni):.2e} (độ thưa {1 - nr / (nu * ni):.5%})")
upc, ipc = d.groupby("user_id").size(), d.groupby("parent_asin").size()
print("Tương tác/người dùng:", q(upc))
print("Tương tác/sản phẩm:", q(ipc), f"| sản phẩm chỉ có 1 tương tác: {(ipc == 1).mean():.1%}")
print("Số từ/review:", q(d.text_words.astype(float)), f"| review rỗng: {(d.text_words == 0).mean():.1%}",
      f"| review <= 5 từ: {(d.text_words <= 5).mean():.1%}")
print(f"Rating: {d.rating.value_counts(normalize=True).sort_index().round(3).to_dict()}; verified {d.verified.mean():.1%}")
S["sample"] = {"window_months": a.window_months, "min_user": a.min_user, "eligible_users": len(eligible),
               "sampled_users": n_s, "users": nu, "items": ni, "interactions": nr, "density": nr / (nu * ni),
               "inter_per_user": q(upc), "inter_per_item": q(ipc), "items_with_1": float((ipc == 1).mean()),
               "text_words": q(d.text_words.astype(float)), "empty_text": float((d.text_words == 0).mean())}

# ---------- 5. Chia theo thời gian 80/10/10 ----------
t_val, t_test = d.timestamp.quantile(0.8), d.timestamp.quantile(0.9)
d["split"] = np.where(d.timestamp < t_val, "train", np.where(d.timestamp < t_test, "val", "test"))
h("Chia theo thời gian")
print(f"t_val = {pd.to_datetime(t_val, unit='ms')}, t_test = {pd.to_datetime(t_test, unit='ms')}")
print(d.split.value_counts().to_dict())


def eval_block(hist, target, name):
    """hist: dữ liệu dùng để học (train hoặc train+val); target: tương tác cần đoán."""
    ic = hist.groupby("parent_asin").size()
    users_hist = set(hist.user_id)
    t = target.copy()
    t["cnt"] = t.parent_asin.map(ic).fillna(0).astype(int)
    t["group"] = np.select([t.cnt == 0, t.cnt <= 5], ["unseen", "sparse"], "dense")
    t["warm_user"] = t.user_id.isin(users_hist)
    tw = t[t.warm_user]
    r = {
        "items_in_hist": int(len(ic)),
        "items_sparse_1_5": int((ic <= 5).sum()), "items_dense_gt5": int((ic > 5).sum()),
        "items_sparse_1_10": int((ic <= 10).sum()),
        "target_interactions": len(t), "target_users": int(t.user_id.nunique()),
        "cold_users": int(t.loc[~t.warm_user, "user_id"].nunique()),
        "warm_users": int(tw.user_id.nunique()),
        "warm_interactions": len(tw),
    }
    for g in ("sparse", "dense", "unseen"):
        r[f"{g}_interactions"] = int((tw.group == g).sum())
        r[f"U_{g}"] = int(tw.loc[tw.group == g, "user_id"].nunique())
    # nhóm nới 1–10
    r["U_sparse_1_10"] = int(tw.loc[(tw.cnt >= 1) & (tw.cnt <= 10), "user_id"].nunique())
    r["sparse_1_10_interactions"] = int(((tw.cnt >= 1) & (tw.cnt <= 10)).sum())
    h(f"{name}")
    print(f"Sản phẩm trong dữ liệu học: {r['items_in_hist']:,} (thưa 1–5: {r['items_sparse_1_5']:,} = "
          f"{r['items_sparse_1_5'] / max(1, r['items_in_hist']):.1%}; dày >5: {r['items_dense_gt5']:,})")
    print(f"Tương tác mục tiêu {r['target_interactions']:,}, người dùng {r['target_users']:,} "
          f"(có lịch sử {r['warm_users']:,}, hoàn toàn mới {r['cold_users']:,})")
    wi = max(1, r["warm_interactions"])
    for g, lbl in (("sparse", "thưa 1–5"), ("dense", "dày >5"), ("unseen", "chưa xuất hiện")):
        print(f"  -> SP {lbl:>15}: {r[f'{g}_interactions']:>6,} tương tác ({r[f'{g}_interactions'] / wi:.1%}), "
              f"|U_g| = {r[f'U_{g}']:,}")
    print(f"  -> nếu nới nhóm thưa thành 1–10: {r['sparse_1_10_interactions']:,} tương tác, |U_g| = {r['U_sparse_1_10']:,}")
    return r


S["val_eval"] = eval_block(d[d.split == "train"], d[d.split == "val"], "VALIDATION (lịch sử = train)")
S["test_eval"] = eval_block(d[d.split != "test"], d[d.split == "test"], "TEST (lịch sử = train + val, sau khi huấn luyện lại)")

# ---------- 6. Độ thưa trong mẫu so với độ phổ biến thật ----------
h("Sản phẩm 'thưa' trong mẫu có thật sự thưa không? (đếm trên TOÀN BỘ người dùng, cùng giai đoạn train)")
train = d[d.split == "train"]
ic_s = train.groupby("parent_asin").size()
w_start = tmax - pd.DateOffset(months=a.window_months)
pop_full = df[(df.dt >= w_start) & (df.timestamp < t_val)].groupby("parent_asin").size()
sp = ic_s[ic_s <= 5].index
full_cnt = pop_full.reindex(sp).fillna(0)
qs = q(full_cnt)
print(f"Với {len(sp):,} sản phẩm thưa trong mẫu, số tương tác trên toàn bộ dữ liệu (trước t_val): {qs}")
print(f"  tỷ lệ có > 50 tương tác toàn cục: {(full_cnt > 50).mean():.1%}; > 500: {(full_cnt > 500).mean():.1%}")
S["sparse_in_sample_full_pop"] = {**qs, "gt50": float((full_cnt > 50).mean()), "gt500": float((full_cnt > 500).mean())}

# ---------- 7. Ghi file ----------
d["item_cnt_train"] = d.parent_asin.map(ic_s).fillna(0).astype(int)
d["item_cnt_full_window"] = d.parent_asin.map(pop_full).fillna(0).astype(int)
d["user_id"] = obj["users"].to_numpy()[d.user_id.to_numpy()]
d["parent_asin"] = obj["items"].to_numpy()[d.parent_asin.to_numpy()]
for s in ("train", "val", "test"):
    d[d.split == s].drop(columns=["dt"]).reset_index(drop=True).to_pickle(out / f"interactions_{s}.pkl")
S["t_val"], S["t_test"] = int(t_val), int(t_test)
(out / "stats.json").write_text(json.dumps(S, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"\nĐã ghi {out}/interactions_{{train,val,test}}.pkl và stats.json")
