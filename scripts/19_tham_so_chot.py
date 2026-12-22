"""R10: điền results/thi_nghiem_2/tham_so_chot.json từ các kết quả đã có trên validation.

Dùng: python scripts/19_tham_so_chot.py [--b-sao] [--lexicon v3] [--out results/thi_nghiem_2/tham_so_chot.json]

Quy tắc theo results/thi_nghiem_2/giao_thuc.md:
- Mục 2 (R02): chiến lược (a), tức lớn nhất NDCG@10 toàn bộ trên validation, trung bình 3 seed; hòa thì chọn β nhỏ hơn
  (rồi γ, λ, k nhỏ hơn). β = 0 (cấu hình A) cũng là một ứng viên của B.
- Mục 10 (R13): áp đúng quy trình đó cho mọi cấu hình B, D, D′ (Q), E của cả hai nhánh:
  nhánh LightGCN đọc results/thi_nghiem_2/tn2_val/fusion_val_seed*.csv,
  nhánh LightCCF đọc results/thi_nghiem_2/r13_cross_backbone/fusion_val_lccf_seed*.csv.
- Mục 3 (R07): B-adapt chỉ có mặt nếu chiến lược đã chọn đạt điều kiện chia đôi (tom_tat.json của R07).
- Mục 9, 10: LightCCF lấy cấu hình R13 (lightccf_chon.json, epoch tốt nhất của seed 0); CAGED lấy cấu hình R12.

--b-sao thêm B* (β = 1, λ = 0; tham số của phân tích bổ sung đợt 1, results/kaggle_2026-12-12/bo_sung/) cùng cặp
B* − A và B* − B-new. Chỉ bật khi nhóm đã quyết định đăng ký B* trước khi đóng băng giao thức.

Script chỉ đọc kết quả validation và file tham số; không đọc test 1 hay test 2.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

T2 = Path("results/thi_nghiem_2")
CRIT = "ndcg@10 all"  # chiến lược (a) của R02
TIE = ["beta", "gamma", "lam", "k"]


def load(pattern: str) -> pd.DataFrame:
    files = sorted(T2.glob(pattern))
    if len(files) != 3:
        raise SystemExit(f"Cần đúng 3 file {pattern}, tìm thấy {len(files)}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def pick(df: pd.DataFrame, configs: tuple[str, ...]) -> dict:
    """Tổ hợp có NDCG@10 toàn bộ trung bình qua 3 seed cao nhất; hòa thì lấy tham số nhỏ hơn."""
    d = df[df.config.isin(configs)].copy()
    if "A" in configs:  # A là β = 0 của B
        d.loc[d.config == "A", "beta"] = 0.0
    m = d.groupby("combo").agg(score=(CRIT, "mean"), n=(CRIT, "size"), **{c: (c, "first") for c in TIE})
    if (m.n != 3).any():
        raise SystemExit(f"Có tổ hợp không đủ 3 seed: {m[m.n != 3].index.tolist()}")
    best = m.score.max()
    tied = m[np.isclose(m.score, best, rtol=0, atol=1e-12)]
    row = tied.sort_values(TIE, na_position="first").iloc[0]
    out = {c: float(row[c]) for c in TIE if not math.isnan(row[c])}
    return {"params": out, "combo": row.name, "score": float(row.score), "n_tied": len(tied)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b-sao", action="store_true", help="đăng ký thêm B* (β = 1, λ = 0)")
    ap.add_argument("--lexicon", default="v3", help="phiên bản luật Opinion Mining dùng cho test 2 (giao thức mục 4)")
    ap.add_argument("--out", type=Path, default=T2 / "tham_so_chot.json")
    a = ap.parse_args()

    tpl = json.loads((T2 / "tham_so_chot.mau.json").read_text(encoding="utf-8"))
    lg, lc = load("tn2_val/fusion_val_seed*.csv"), load("r13_cross_backbone/fusion_val_lccf_seed*.csv")

    want = {  # tên cấu hình test 2 → (lưới, cấu hình trong lưới, phần cố định thêm vào)
        "B-new": (lg, ("A", "B"), {"config": "B", "lam": 0.0}),
        "E-new": (lg, ("E",), {"config": "E"}),
        "D-new": (lg, ("D",), {"config": "D"}),
        "Q-new": (lg, ("D'",), {"config": "D'"}),
        "LCCF-B": (lc, ("A", "B"), {"config": "B", "backbone": "lightccf", "lam": 0.0}),
        "LCCF-D": (lc, ("D",), {"config": "D", "backbone": "lightccf"}),
        "LCCF-Q": (lc, ("D'",), {"config": "D'", "backbone": "lightccf"}),
        "LCCF-E": (lc, ("E",), {"config": "E", "backbone": "lightccf"}),
    }
    cfgs = dict(tpl["configs"])
    chosen = {}
    for name, (df, src, fixed) in want.items():
        r = pick(df, src)
        chosen[name] = r
        cfgs[name] = {**fixed, **r["params"]}

    # Đối chiếu với kết quả R02 đã merge: B-new và E-new phải trùng
    r02 = pd.read_csv(T2 / "r02_chon_beta/so_sanh_chien_luoc.csv").set_index("chien_luoc").loc["a"]
    if (chosen["B-new"]["combo"].replace("A", "B|beta0|lam0") != r02.combo_B_new
            or chosen["E-new"]["combo"] != r02.combo_E_new):
        raise SystemExit(f"Lệch với R02: {chosen['B-new']['combo']}, {chosen['E-new']['combo']} so với "
                         f"{r02.combo_B_new}, {r02.combo_E_new}")

    r07 = json.loads((T2 / "r07_beta_theo_nhom/tom_tat.json").read_text(encoding="utf-8"))["ket_qua"]["a"]
    if r07["dat_dieu_kien"]:
        cfgs["B-adapt"] = {"config": "B", "lam": 0.0, "beta_by_group": r07["beta_theo_nhom"]}
    else:
        cfgs.pop("B-adapt", None)

    pairs = [p for p in tpl["pairs"] if all(x in cfgs or x in ("LightCCF", "CAGED") for x in p)]
    if a.b_sao:
        cfgs["B*"] = {"config": "B", "beta": 1.0, "lam": 0.0}
        pairs += [["B*", "A"], ["B*", "B-new"]]

    r12 = json.loads((T2 / "r12_baseline_2025/tham_so_r12.json").read_text(encoding="utf-8"))
    r13 = json.loads((T2 / "r13_cross_backbone/lightccf_chon.json").read_text(encoding="utf-8"))
    cg = r12["CAGED"]
    baselines = {
        "LightCCF": {"model": "lightccf", **r13["params"], "epochs": int(r13["epochs_by_seed"]["0"])},
        "CAGED": {"model": "caged", **cg["params"], **cg["fixed"], "epochs": int(cg["best_epoch"]),
                  "caged_updates": cg["caged_updates"]},
    }

    out = {
        "_ghi_chu": ("Sinh bằng scripts/19_tham_so_chot.py từ kết quả validation: chiến lược (a) của R02 áp cho cả hai "
                     "nhánh (giao thức mục 2 và 10), B-adapt theo R07, baseline 2025 theo R12/R13. "
                     + ("Có đăng ký B* (β = 1). " if a.b_sao else "Chưa đăng ký B* (chờ nhóm quyết định). ")
                     + "Sửa file này bằng cách chạy lại script, không sửa tay."),
        "lexicon_version": a.lexicon,
        "profile_variant": tpl["profile_variant"],
        "lightgcn": tpl["lightgcn"],
        "configs": cfgs,
        "baselines_2025": baselines,
        "pairs": pairs,
        "did_pairs": tpl["did_pairs"],
        "explain_model": tpl["explain_model"],
        "n_explanations": tpl["n_explanations"],
    }
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'cấu hình':<8} {'tổ hợp':<32} {'NDCG@10 val (tb 3 seed)':>24}  hòa")
    for name, r in chosen.items():
        print(f"{name:<8} {r['combo']:<32} {r['score']:>24.6f}  {r['n_tied']}")
    print("B-adapt:", cfgs.get("B-adapt", "không dùng"))
    print("Baseline 2025:", json.dumps(baselines, ensure_ascii=False))
    print("Đã ghi", a.out)


if __name__ == "__main__":
    main()
