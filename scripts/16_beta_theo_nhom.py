"""R07: chọn β riêng cho từng nhóm người dùng (theo số tương tác) trên validation, thí nghiệm 2.

Dùng: python scripts/16_beta_theo_nhom.py data/w18_all_end0331 results/thi_nghiem_2/tn2_val
        [--out results/thi_nghiem_2/r07_beta_theo_nhom]

Quy tắc ghi trước trong results/thi_nghiem_2/giao_thuc.md, mục 3:
- nhóm người dùng theo số tương tác trong train: ≤ 3, 4–5, ≥ 6;
- ứng viên β ∈ {0 (A); 0.1; 0.3; 0.5; 1; 2; 4}, λ = 0;
- mỗi chiến lược của R02 (a: NDCG@10 toàn bộ, b: Recall@100 nhóm thưa, c: J với α = 0.5) chọn β cho từng
  nhóm trên người dùng của nhóm đó, chỉ số lấy trung bình qua 3 seed; hòa thì chọn β nhỏ hơn;
- so B-adapt với B một β (cùng chiến lược) bằng 20 lần chia đôi người dùng: chọn trên một nửa, chấm trên nửa kia;
- J của chiến lược c chuẩn hóa bằng giá trị của A trên toàn bộ validation (một hằng số chung cho mọi nhóm, mọi lần
  chia), vì trong một nhóm nhỏ A có thể không trúng sản phẩm thưa nào.

Chỉ đọc chỉ số theo người dùng của validation (per_user_val_seed*.csv.gz), không đọc test.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aspectrec import cfdata  # noqa: E402
from aspectrec.pipeline import USER_BOUNDS as BOUNDS  # noqa: E402  ≤ 3 | 4–5 | ≥ 6
from aspectrec.pipeline import USER_GROUPS as GROUPS  # noqa: E402

ALPHA = 0.5
STRATEGIES = ("a", "b", "c")
N_SPLITS = 20


def user_group(n: pd.Series) -> pd.Series:
    return pd.cut(n, [0, BOUNDS[0], BOUNDS[1], np.inf], labels=list(GROUPS)).astype(str)


def beta_of(combo: str) -> float | None:
    if combo == "A":
        return 0.0
    m = re.fullmatch(r"B\|beta([\d.]+)\|lam0", combo)
    return float(m.group(1)) if m else None


def load(per_user_dir: Path) -> pd.DataFrame:
    """Bảng dài: seed, user_id, group (all/sparse/dense), beta, ndcg, rec100."""
    parts = []
    for f in sorted(per_user_dir.glob("per_user_val_seed*.csv.gz")):
        seed = int(re.search(r"seed(\d+)", f.name).group(1))
        d = pd.read_csv(f, usecols=["user_id", "group", "combo", "ndcg@10", "recall@100"], dtype={"user_id": str})
        d["beta"] = d.combo.map(beta_of)
        d = d.dropna(subset=["beta"])
        d = d[d.group.isin(["all", "sparse", "dense"])]
        parts.append(d.assign(seed=seed).rename(columns={"ndcg@10": "ndcg", "recall@100": "rec100"}))
    if not parts:
        sys.exit(f"Không thấy per_user_val_seed*.csv.gz trong {per_user_dir}")
    return pd.concat(parts, ignore_index=True).drop(columns="combo")


class Table:
    """Giá trị theo (seed, người dùng, nhóm đáp án) × β, để chấm nhanh một chính sách β theo nhóm người dùng."""

    def __init__(self, long: pd.DataFrame, ugroup: pd.Series):
        self.betas = np.array(sorted(long.beta.unique()))
        key = ["seed", "user_id", "group"]
        self.nd = long.pivot_table(index=key, columns="beta", values="ndcg").reindex(columns=self.betas)
        self.rc = long.pivot_table(index=key, columns="beta", values="rec100").reindex(columns=self.betas)
        idx = self.nd.index
        self.user = idx.get_level_values("user_id").to_numpy()
        self.tgroup = idx.get_level_values("group").to_numpy()
        self.ugroup = ugroup.reindex(self.user).to_numpy()
        if pd.isna(self.ugroup).any():
            raise ValueError("có người dùng được chấm không có trong train")
        self.NDv, self.RCv = self.nd.to_numpy(), self.rc.to_numpy()

    def metrics(self, mask: np.ndarray, policy: dict[str, float]) -> dict[str, float]:
        """Chỉ số trung bình trên các dòng mask, mỗi người dùng dùng β của nhóm mình."""
        col = np.array([np.searchsorted(self.betas, policy[g]) for g in self.ugroup])
        rows = np.arange(len(col))
        nd, rc = self.NDv[rows, col], self.RCv[rows, col]
        out = {}
        for name, tg, v in (("ndcg@10 all", "all", nd), ("ndcg@10 dense", "dense", nd),
                            ("recall@100 sparse", "sparse", rc), ("recall@100 all", "all", rc)):
            m = mask & (self.tgroup == tg)
            out[name] = float(v[m].mean()) if m.any() else np.nan
        return out


def criterion(strategy: str, m: dict, base: dict) -> float:
    if strategy == "a":
        return m["ndcg@10 all"]
    if strategy == "b":
        return m["recall@100 sparse"]
    return (ALPHA * m["ndcg@10 dense"] / base["ndcg@10 dense"]
            + (1 - ALPHA) * m["recall@100 sparse"] / base["recall@100 sparse"])


def choose(t: Table, mask: np.ndarray, strategy: str, base: dict) -> float:
    """β tốt nhất theo chiến lược trên các dòng mask (một β cho mọi người); hòa thì lấy β nhỏ hơn."""
    one = lambda b: {g: b for g in GROUPS}  # noqa: E731
    scores = [criterion(strategy, t.metrics(mask, one(b)), base) for b in t.betas]
    return float(t.betas[int(np.nanargmax(scores))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_dir")
    ap.add_argument("per_user_dir")
    ap.add_argument("--out", default="results/thi_nghiem_2/r07_beta_theo_nhom")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    n_train = cfdata.read_split(a.split_dir, "train").groupby("user_id").size()
    t = Table(load(Path(a.per_user_dir)), user_group(n_train))
    all_rows = np.ones(len(t.user), dtype=bool)
    base = t.metrics(all_rows, {g: 0.0 for g in GROUPS})  # A trên toàn bộ validation: hằng số chuẩn hóa của J

    # 1. Đường β theo nhóm người dùng (mô tả, trên toàn bộ validation)
    rows = []
    for g in GROUPS:
        mg = t.ugroup == g
        n_users = len(np.unique(t.user[mg]))
        n_sparse = len(np.unique(t.user[mg & (t.tgroup == "sparse")]))
        for b in t.betas:
            rows.append({"nhom": g, "beta": b, "n_users": n_users, "n_users_thua": n_sparse,
                         **t.metrics(mg, {x: b for x in GROUPS})})
    curve = pd.DataFrame(rows)
    curve.to_csv(out / "duong_beta_theo_nhom.csv", index=False)

    # 2. β chọn cho từng nhóm và cho mọi người, theo từng chiến lược (toàn bộ validation)
    chosen = {s: {"single": choose(t, all_rows, s, base),
                  **{g: choose(t, t.ugroup == g, s, base) for g in GROUPS}} for s in STRATEGIES}

    # 3. Chia đôi người dùng 20 lần: chọn trên một nửa, chấm trên nửa kia
    users = np.unique(t.user)
    evals = []
    for k in range(N_SPLITS):
        rng = np.random.default_rng(k)
        half = set(rng.choice(users, size=len(users) // 2, replace=False))
        fit = np.array([u in half for u in t.user])
        hold = ~fit
        for s in STRATEGIES:
            pol_adapt = {g: choose(t, fit & (t.ugroup == g), s, base) for g in GROUPS}
            b1 = choose(t, fit, s, base)
            m_ad, m_1 = t.metrics(hold, pol_adapt), t.metrics(hold, {g: b1 for g in GROUPS})
            c_ad, c_1 = criterion(s, m_ad, base), criterion(s, m_1, base)
            evals.append({"lan_chia": k, "chien_luoc": s, "beta_mot": b1,
                          **{f"beta_{g}": pol_adapt[g] for g in GROUPS},
                          "tieu_chi_adapt": c_ad, "tieu_chi_mot_beta": c_1, "chenh": c_ad - c_1,
                          **{f"adapt {m}": v for m, v in m_ad.items()},
                          **{f"mot_beta {m}": v for m, v in m_1.items()}})
    ev = pd.DataFrame(evals)
    ev.to_csv(out / "danh_gia_chia_doi.csv", index=False)

    summary = {}
    for s in STRATEGIES:
        e = ev[ev.chien_luoc == s]
        summary[s] = {"beta_theo_nhom": {g: chosen[s][g] for g in GROUPS}, "beta_mot": chosen[s]["single"],
                      "chenh_trung_binh": float(e.chenh.mean()), "so_lan_duong": int((e.chenh > 0).sum()),
                      "so_lan_chia": int(len(e)),
                      "dat_dieu_kien": bool(e.chenh.mean() > 0 and (e.chenh > 0).sum() >= 15)}
    meta = {"nhom": dict(zip(GROUPS, ["≤ 3", "4–5", "≥ 6"], strict=True)), "alpha": ALPHA, "chuan_hoa_A": base,
            "betas": [float(b) for b in t.betas], "so_seed": int(len(np.unique(t.nd.index.get_level_values("seed")))),
            "ket_qua": summary}
    (out / "tom_tat.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(curve.round(4).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
