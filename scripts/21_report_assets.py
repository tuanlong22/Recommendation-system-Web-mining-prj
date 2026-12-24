"""Sinh bảng và dữ liệu hình cho báo cáo LaTeX song ngữ từ kết quả đã lưu trong results/.

  python scripts/21_report_assets.py

Đầu ra:
- HUST-Report-Theme/generated/: thân bảng (.tex) và dữ liệu hình (.dat). Hai bản báo cáo dùng chung các file này;
  số được bọc trong \\num nên tự đổi dấu thập phân theo ngôn ngữ.
- results/thi_nghiem_2/bo_sung_bao_cao/: thống kê khám phá và các phép bootstrap BỔ SUNG (làm sau khi đã xem test),
  tính lại từ chỉ số theo người dùng đã lưu. Không chọn tham số nào từ các số này.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aspectrec import metrics  # noqa: E402

R1 = ROOT / "results/kaggle_2026-12-12"
R2 = ROOT / "results/thi_nghiem_2"
GEN = ROOT / "HUST-Report-Theme/generated"
SUP = R2 / "bo_sung_bao_cao"
GEN.mkdir(parents=True, exist_ok=True)
SUP.mkdir(parents=True, exist_ok=True)
MINUS_PAIR = " − "


def num(x, d=4):
    return "--" if x is None or pd.isna(x) else f"\\num{{{x:.{d}f}}}"


def integer(x):
    return f"\\num{{{int(np.floor(x + 0.5))}}}"


def signed(x, d=4):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "")
    return f"\\num{{{s}}}" if float(s) <= 0 else f"\\num[print-implicit-plus]{{{s}}}"


def ci(lo, hi, d=4):
    return f"\\CIb{{{signed_raw(lo, d)}}}{{{signed_raw(hi, d)}}}"


def signed_raw(x, d):
    s = f"{x:.{d}f}"
    return s.replace("-", "") if float(s) == 0 else s


def write(name, lines):
    text = "% Sinh bằng scripts/21_report_assets.py, không sửa tay.\n" + "\n".join(lines) + "\n"
    (GEN / name).write_text(text, encoding="utf-8")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 1. Dữ liệu theo giai đoạn và EDA
val = load(R2 / "tn2_val/run_lgcn_val_seed0.json")["data"]
t1 = load(R2 / "r12_baseline_2025/caged_test1_run.json")["data"]
t2 = load(R2 / "stats_test2.json")
man = load(R2 / "tn2_test/manifest_goi_du_lieu.json")
stages = [("Validation", val, man["stage_val"]), ("Test 1", t1, man["stage_test"]), ("Test 2", t2, man["stage_test2"])]
rows = []
for label_key, get in [
    ("rowLearnInter", lambda d, m: integer(d["n_learn_rows"])),
    ("rowLearnUsers", lambda d, m: integer(d["n_users"])),
    ("rowLearnItems", lambda d, m: integer(d["n_items"])),
    ("rowSparseItems", lambda d, m: num(100 * d["pct_sparse_items"], 1) + "\\%"),
    ("rowEvalUsers", lambda d, m: integer(d["n_eval_users"])),
    ("rowTruth", lambda d, m: integer(sum(d["truth_by_group"].values()))),
    ("rowTruthSparse", lambda d, m: integer(d["truth_by_group"]["sparse"])),
    ("rowTruthDense", lambda d, m: integer(d["truth_by_group"]["dense"])),
    ("rowTruthUnseen", lambda d, m: integer(d["truth_by_group"]["unseen"])),
    ("rowUsersSparse", lambda d, m: integer(d["users_by_group"]["sparse"])),
    ("rowUsersDense", lambda d, m: integer(d["users_by_group"]["dense"])),
    ("rowProfUsers", lambda d, m: num(100 * m["n_users_profile"] / d["n_users"], 1) + "\\%"),
    ("rowProfItems", lambda d, m: num(100 * m["n_items_profile"] / d["n_items"], 1) + "\\%"),
    ("rowAspPerReview", lambda d, m: num(m["n_review_aspect_rows"] / m["n_reviews"], 2)),
]:
    rows.append(f"\\{label_key} & " + " & ".join(get(d, m) for _, d, m in stages) + r" \\")
    if label_key in ("rowSparseItems", "rowUsersDense"):
        rows.append(r"\midrule")
write("tab_data.tex", rows)

# Cơ cấu danh mục và lượt mua (%), phục vụ Hình EDA 1
cat = ["idx sparse dense"]
buy = ["idx sparse dense unseen"]
for k, (_, d, _m) in enumerate(stages):
    s = 100 * d["pct_sparse_items"]
    cat.append(f"{k} {s:.4f} {100 - s:.4f}")
    g = d["truth_by_group"]
    n = sum(g.values())
    buy.append(f"{k} " + " ".join(f"{100 * g[x] / n:.4f}" for x in ("sparse", "dense", "unseen")))
(GEN / "eda_catalogue.dat").write_text("\n".join(cat) + "\n")
(GEN / "eda_purchases.dat").write_text("\n".join(buy) + "\n")

pu_val = pd.read_csv(R2 / "tn2_val/per_user_val_seed0.csv.gz")
pu_t1 = pd.read_csv(R1 / "bo_sung/per_user_test_bo_sung.csv.gz")
pu_t2 = pd.read_csv(R2 / "tn2_test/per_user_test2.csv.gz")
eda, hist = [], {}
bins, labels = [0, 1, 2, 3, 4, 5, 10, 10**9], ["1", "2", "3", "4", "5", "6-10", ">10"]
for stage, pu in [("val", pu_val), ("test1", pu_t1), ("test2", pu_t2)]:
    a = pu[pu.combo == "A"]
    n = a[a.group == "all"].set_index("u").n_truth
    p = a[a.group != "all"].pivot(index="u", columns="group", values="n_truth").fillna(0)
    un = p["unseen"] / p.sum(axis=1)
    hist[stage] = 100 * pd.cut(n, bins, labels=labels).value_counts(sort=False) / len(n)
    eda.append({"stage": stage, "n_eval_users": len(n), "n_truth": int(n.sum()), "median_truth": n.median(),
                "mean_truth": n.mean(), "max_truth": int(n.max()), "recall_ceiling": (1 - un).mean(),
                "users_all_reachable": (un == 0).mean(), "users_mixed": ((un > 0) & (un < 1)).mean(),
                "users_none_reachable": (un == 1).mean(), "users_with_sparse": (p["sparse"] > 0).mean()})
eda = pd.DataFrame(eda)
eda.to_csv(SUP / "eda_nguoi_dung.csv", index=False)
h = pd.DataFrame(hist).rename_axis("bin").reset_index()
h.to_csv(SUP / "eda_phan_bo_luot_mua.csv", index=False)
h.insert(0, "idx", range(len(h)))
h.drop(columns="bin").to_csv(GEN / "eda_truth_hist.dat", sep=" ", index=False, float_format="%.4f")
r = eda[["users_all_reachable", "users_mixed", "users_none_reachable", "recall_ceiling"]] * 100
r.insert(0, "idx", range(len(r)))
r.columns = ["idx", "all", "mixed", "none", "ceiling"]
r.to_csv(GEN / "eda_reach.dat", sep=" ", index=False, float_format="%.4f")

# ------------------------------------------------------------------ 2. Bảng kết quả
MET = ["ndcg@10 all", "recall@20 all", "recall@100 all", "ndcg@10 dense", "recall@100 sparse"]


def result_row(name, s, best, hit=True):
    cells = []
    for m in MET:
        v = num(s[m])
        cells.append(f"\\textbf{{{v}}}" if best and round(s[m], 4) == best[m] else v)
    cells += [integer(s["hits@10 sparse"]), integer(s["median_best_rank sparse"])]
    return f"{name} & " + " & ".join(cells) + r" \\"


def summary_series(path):
    d = pd.read_csv(path).set_index("group")
    return {f"{m} {g}": d.loc[g, m] for g in ("all", "sparse", "dense") for m in
            ("ndcg@10", "recall@20", "recall@100", "median_best_rank", "hits@10")}


b1 = pd.read_csv(R1 / "bang2_test.csv").set_index("combo")
b1x = pd.read_csv(R1 / "bo_sung/bang_bo_sung_test.csv").set_index("combo")
lc1 = summary_series(R2 / "r12_baseline_2025/lightccf_test1_summary.csv")
cg1 = summary_series(R2 / "r12_baseline_2025/caged_test1_summary.csv")
base = [("Popularity", b1.loc["POP"]), ("BPR-MF", b1.loc["BPR"]), ("LightGCN (A)", b1.loc["A"]), ("CAGED", cg1),
        ("LightCCF", lc1)]
main = [("B", b1.loc["B"]), ("C", b1.loc["C"]), ("D", b1.loc["D"]), (r"D$'$", b1.loc["D'"]), ("E", b1.loc["E"])]
extra = [(r"B$^{\ast}$", b1x.loc["B@sparse"]), (r"E$^{\ast}$", b1x.loc["E@sparse"]), (r"\cfgPPR", b1x.loc["PPR"])]
out = [result_row(n, s, None) for n, s in base] + [r"\midrule"] + [result_row(n, s, None) for n, s in main]
out += [r"\midrule", r"\multicolumn{8}{@{}l}{\textit{\supplementaryRow}} \\"] + [result_row(n, s, None) for n, s in extra]
write("tab_test1.tex", out)

b2 = pd.read_csv(R2 / "tn2_test/bang_test2.csv").set_index("combo")
best2 = {m: b2[m].round(4).max() for m in MET}
order = [[("Popularity", "POP"), ("LightGCN (A)", "A"), ("CAGED", "CAGED"), ("LightCCF", "LightCCF"), (r"\cfgPPR", "PPR")],
         [("B", "B"), ("B-new", "B-new"), ("B-adapt", "B-adapt"), (r"B$^{\ast}$", "B*"), ("D-new", "D-new"),
          ("Q-new", "Q-new"), ("E-new", "E-new")],
         [("LCCF-B", "LCCF-B"), ("LCCF-D", "LCCF-D"), ("LCCF-Q", "LCCF-Q"), ("LCCF-E", "LCCF-E")]]
out = []
for k, block in enumerate(order):
    out += ([r"\midrule"] if k else []) + [result_row(n, b2.loc[c], best2) for n, c in block]
write("tab_test2.tex", out)

# Baseline trên validation (seed 0)
bv = pd.read_csv(R1 / "baseline_val.csv").set_index("run")
cv = pd.read_csv(R2 / "r12_baseline_2025/chon_val.csv").set_index("model")
lv = pd.read_csv(R2 / "r13_cross_backbone/lightccf_val_luoi_mo_rong.csv")
lv = lv[(lv.tau == 0.36) & (lv.ssl_lambda == 10)].iloc[0]
cols = ["ndcg@10", "recall@20", "recall@100", "ndcg@10 dày", "recall@100 thưa"]
out = []
for n, run in [("Popularity", "pop_val"), ("BPR-MF", "bpr_lr1e-3_reg1e-5_val"), ("LightGCN", "lgcn3_lr1e-3_reg1e-4_val")]:
    s = bv.loc[run]
    ep = "--" if pd.isna(s.best_epoch) else integer(s.best_epoch)
    out.append(f"{n} & {ep} & " + " & ".join(num(s[c]) for c in cols) + r" \\")
for n, s, ep in [("CAGED", cv.loc["CAGED"], cv.loc["CAGED", "best_epoch"]),
                 (r"LightCCF ($\tau=\num{0.28}$, $\alpha=5$)", cv.loc["LightCCF"], cv.loc["LightCCF", "best_epoch"]),
                 (r"LightCCF ($\tau=\num{0.36}$, $\alpha=10$)", lv, lv.best_epoch)]:
    out.append(f"{n} & {integer(ep)} & " + " & ".join(num(s[c]) for c in MET) + r" \\")
write("tab_baseline_val.tex", out)

# Độ ổn định theo seed trên test 1
sd = pd.read_csv(R2 / "tn2_val/on_dinh_seed_tong_hop.csv")
out = []
for st in ("val", "test1"):
    for c, n in [("A", "A"), ("B", "B"), ("E", "E"), ("B@sparse", r"B$^{\ast}$"), ("E@sparse", r"E$^{\ast}$")]:
        s = sd[(sd.stage == st) & (sd.config == c)].iloc[0]
        cells = [f"{num(s[m + ' mean'])} $\\pm$ {num(s[m + ' std'])}" for m in
                 ("ndcg@10 all", "recall@100 all", "ndcg@10 dense", "recall@100 sparse")]
        out.append((r"\stageVal" if st == "val" else r"\stageTestOne") + f" & {n} & " + " & ".join(cells) + r" \\")
    if st == "val":
        out.append(r"\midrule")
write("tab_seed.tex", out)


# ------------------------------------------------------------------ 3. Bootstrap đã lưu -> hình và bảng
def forest(df, keys, path):
    """Mỗi dòng một cặp: vị trí y, hiệu, khoảng tin cậy (đơn vị 10^-3)."""
    lines = {True: ["y x lo hi"], False: ["y x lo hi"]}
    for (pair, y) in keys:
        s = df[df["so sánh"] == pair].iloc[0]
        d, lo, hi = 1000 * s.delta, 1000 * s.ci_low, 1000 * s.ci_high
        sig = bool(s["có ý nghĩa"])
        lines[sig].append(f"{y} {d:.5f} {d - lo:.5f} {hi - d:.5f}")
    for sig, suffix in ((True, "sig"), (False, "ns")):
        if len(lines[sig]) == 1:
            lines[sig].append("nan nan nan nan")
        (GEN / f"{path}_{suffix}.dat").write_text("\n".join(lines[sig]) + "\n")


bt1 = pd.read_csv(R1 / "bootstrap_test.csv")
bt1x = pd.read_csv(R1 / "bo_sung/bootstrap_bo_sung.csv")
bt2 = pd.read_csv(R2 / "tn2_test/bootstrap_test2.csv")
did = pd.read_csv(R2 / "tn2_test/bootstrap_hieu_hai_hieu_test2.csv")
k1 = [("B − A", 5), ("C − B", 4), ("D − A", 3), ("D − D'", 2), ("E − A", 1), ("E − B", 0)]
bt1all = pd.concat([bt1, bt1x[bt1x["so sánh"] == "E − B"]])
k2 = [("B-new − A", 7), ("B* − A", 6), ("E-new − B-new", 5), ("D-new − Q-new", 4), ("B-adapt − B-new", 3),
      ("LCCF-B − LightCCF", 2), ("LCCF-E − LCCF-B", 1), ("LCCF-D − LCCF-Q", 0)]
for df, keys, tag in ((bt1all, k1, "t1"), (bt2, k2, "t2")):
    for g, m, sfx in (("all", "ndcg@10", "ndcg"), ("all", "recall@100", "r100"), ("sparse", "recall@100", "r100s")):
        forest(df[(df.group == g) & (df.metric == m)], keys, f"forest_{tag}_{sfx}")


def boot_rows(df, pairs, groups=(("all", "ndcg@10"), ("all", "recall@100"), ("sparse", "recall@100"))):
    out = []
    for p, name in pairs:
        cells = []
        for g, m in groups:
            s = df[(df["so sánh"] == p) & (df.group == g) & (df.metric == m)].iloc[0]
            c = f"{signed(s.delta)} {ci(s.ci_low, s.ci_high)}"
            cells.append(f"\\textbf{{{c}}}" if s["có ý nghĩa"] else c)
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    return out


def tex(p):
    return p.replace(MINUS_PAIR, " $-$ ").replace("B*", r"B$^{\ast}$").replace("D'", r"D$'$").replace(
        "B@sparse", r"B$^{\ast}$").replace("E@sparse", r"E$^{\ast}$").replace("PPR", r"\cfgPPR").replace("−", "$-$")


write("tab_boot_t1.tex", boot_rows(bt1all, [(p, tex(p)) for p, _ in k1]))
write("tab_boot_t1x.tex", boot_rows(bt1x, [(p, tex(p)) for p in
                                           ("B@sparse − A", "E@sparse − A", "E@sparse − B@sparse", "PPR − A")]))
write("tab_boot_t2.tex", boot_rows(bt2, [(p, tex(p)) for p in bt2["so sánh"].unique()]))
# Tên cặp quá dài cho bảng nên dùng macro; chú thích bảng ghi đủ định nghĩa.
DID_LABEL = {"(LCCF-B": r"\didPPR", "(LCCF-E": r"\didAsp"}
write("tab_did.tex", boot_rows(did, [(p, DID_LABEL[p.split()[0]]) for p in did["so sánh"].unique()]))

# ------------------------------------------------------------------ 4. Bootstrap bổ sung cho báo cáo
rd = ["ndcg@10", "recall@100"]
cur = {k: v for k, v in pu_t2.groupby("combo")}
one = {k: v for k, v in pu_t1.groupby("combo")}
one["LightCCF"] = pd.read_csv(R2 / "r12_baseline_2025/lightccf_test1_per_user.csv.gz")


def boot(x, y):
    m = x.merge(y, on=["u", "group"], suffixes=("_x", "_y"))
    for g in ("all", "sparse", "dense"):
        s = m[m.group == g]
        for met in rd:
            d, lo, hi = metrics.bootstrap_ci((s[f"{met}_x"] - s[f"{met}_y"]).to_numpy(), n=1000, seed=0)
            yield {"group": g, "metric": met, "delta": d, "ci_low": lo, "ci_high": hi, "n_users": len(s),
                   "có ý nghĩa": bool(lo > 0 or hi < 0)}


# Kiểm tra: phải lặp lại đúng số đã lưu trước khi tính cặp mới
chk = next(boot(cur["B-new"], cur["A"]))
old = bt2[(bt2["so sánh"] == "B-new − A") & (bt2.group == "all") & (bt2.metric == "ndcg@10")].iloc[0]
assert np.allclose([chk["delta"], chk["ci_low"], chk["ci_high"]], [old.delta, old.ci_low, old.ci_high], atol=1e-9)
sup = []
for tag, d, x, y in [("test2", cur, "B", "A"), ("test2", cur, "E-new", "B"), ("test2", cur, "LightCCF", "A"),
                     ("test1", one, "LightCCF", "A")]:
    sup += [{"tập": tag, "so sánh": f"{x} − {y}", **r} for r in boot(d[x], d[y])]
sup = pd.DataFrame(sup)
sup.to_csv(SUP / "bootstrap_bo_sung.csv", index=False)
rows = []
for tag, macro in (("test1", r"\stageTestOne"), ("test2", r"\stageTestTwo")):
    s = sup[sup["tập"] == tag]
    rows += boot_rows(s, [(p, f"{macro}: {tex(p)}") for p in s["so sánh"].unique()])
write("tab_boot_sup.tex", rows)

# ------------------------------------------------------------------ 5. Đường beta và phân bố thứ hạng
two = pd.read_csv(R2 / "r13_cross_backbone/duong_beta_hai_nhanh.csv", header=[0, 1], index_col=0)
two = two.dropna(how="all")
lines = ["idx gn gr cn cr"]
for k, (_, s) in enumerate(two.iterrows()):
    v = [s[(b, m)] for b in ("LightGCN", "LightCCF") for m in ("ndcg@10 all", "recall@100 sparse")]
    lines.append(f"{k} " + " ".join(f"{1000 * float(x):.5f}" for x in v))
(GEN / "beta_curves.dat").write_text("\n".join(lines) + "\n")

pop2 = pd.read_csv(R2 / "tn2_test/pop_test2_per_user.csv.gz")
grid = np.unique(np.round(np.logspace(0, np.log10(87521), 90)).astype(int))
for g in ("sparse", "dense"):
    o = pd.DataFrame({"rank": grid})
    for name, d in [("pop", pop2), ("lgcn", cur["A"]), ("ppr", cur["PPR"]), ("lccf", cur["LightCCF"])]:
        rk = np.sort(d[d.group == g].best_rank.fillna(np.inf).to_numpy())
        o[name] = 100 * np.searchsorted(rk, grid, side="right") / len(rk)
    o.to_csv(GEN / f"rank_cdf_{g}.dat", sep=" ", index=False, float_format="%.4f")

# ------------------------------------------------------------------ 6. Opinion Mining và lời giải thích
o1, o2 = load(ROOT / "gold/ket_qua_test.json"), load(R2 / "r05_gold_g2/ket_qua_v3_g2.json")
dev, hu = load(ROOT / "gold/ket_qua_dev.json"), load(ROOT / "gold/ket_qua_huliu_nokia.json")
out = []
for macro, o in ((r"\goldDev", dev), (r"\goldTest", o1), (r"\goldGtwo", o2), (r"\goldHu", hu)):
    d = o["detection"]
    out.append(f"{macro} & {integer(o['n_reviews'])} & {integer(o['n_gold'])} & " + " & ".join(
        num(x, 2) for x in (d["P"], d["R"], d["F1"], o["pair"]["F1"], o["sentiment_macro_f1"])) + r" \\")
write("tab_opinion.tex", out)
keys = ["battery", "durability", "protection", "design", "grip", "fit", "price", "install", "display", "performance",
        "camera"]
lines = ["y f1 f2"]
for k, a in enumerate(reversed(keys)):
    lines.append(f"{k} " + " ".join(f"{o['per_aspect'][a]['F1']:.4f}" if a in o["per_aspect"] else "nan" for o in (o1, o2)))
(GEN / "aspect_f1.dat").write_text("\n".join(lines) + "\n")
ex = pd.read_csv(R1 / "giai_thich/ket_qua_cham_giai_thich.csv")
out = []
for macro, s in zip((r"\critEvidence", r"\critInterest", r"\critBoth"), ex.itertuples(index=False), strict=True):
    out.append(f"{macro} & " + " & ".join(num(100 * v, 1) for v in (s[1], s[2], s[3], s[5])) + f" & {num(s[6], 2)} \\\\")
write("tab_explain.tex", out)

(SUP / "README.md").write_text("""# Thống kê và phân tích bổ sung cho báo cáo cuối

Sinh bằng `python scripts/21_report_assets.py` từ chỉ số theo người dùng đã lưu; không chạy lại mô hình nào.

- `eda_nguoi_dung.csv`: lượt mua mỗi người dùng được chấm và trần Recall (tỷ lệ đáp án có trong dữ liệu học, trung bình
  theo người dùng) trên validation, test 1, test 2.
- `eda_phan_bo_luot_mua.csv`: phân bố số lượt mua mỗi người dùng (%).
- `bootstrap_bo_sung.csv`: **phân tích bổ sung**, làm sau khi đã xem test 1 và test 2, không nằm trong các cặp đăng ký
  trước. Bootstrap 1.000 lần theo người dùng, seed 0, cùng hàm với các lần chạy chính (script kiểm tra lặp lại đúng số
  của B-new − A trước khi tính). Không dùng để chọn tham số.
""", encoding="utf-8")
print(eda.round(4).to_string())
print(sup[sup.group != "dense"].round(5).to_string())
