"""R02: so sánh ba chiến lược chọn β trên validation, thí nghiệm 2.

Dùng: python scripts/17_chon_beta.py results/thi_nghiem_2/tn2_val
        [--out results/thi_nghiem_2/r02_chon_beta]

Quy tắc ghi trước trong results/thi_nghiem_2/giao_thuc.md, mục 2:
- ứng viên β ∈ {0 (A); 0.1; 0.3; 0.5; 1; 2; 4}, λ = 0, chỉ số trung bình qua 3 seed;
- ba chiến lược: (a) NDCG@10 toàn bộ, (b) Recall@100 nhóm thưa,
  (c) J(β) = α · NDCG@10_dày / NDCG@10_dày(A) + (1 − α) · Recall@100_thưa / Recall@100_thưa(A), α = 0.5;
- hòa thì chọn β nhỏ hơn;
- E-new chọn trong các tổ hợp E (β, γ, λ, k) theo đúng tiêu chí của chiến lược.

Chỉ đọc fusion_val_seed*.csv (validation, 3 seed), không đọc test.
"""
from __future__ import annotations

import argparse
import json
import re
from html import escape
from math import floor, log10
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA = 0.5
STRATEGIES = {"a": ("NDCG@10 toàn bộ", "ndcg@10 all"), "b": ("Recall@100 nhóm thưa", "recall@100 sparse"),
              "c": ("J (α = 0,5)", "J")}
METRICS = ["ndcg@10 all", "ndcg@10 dense", "recall@100 sparse", "hits@10 sparse"]

W, H = 1100, 360
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e4e4e4", "#ffffff"
S1, S2 = "#257de0", "#f47230"


def vn(x: float, nd: int = 2) -> str:
    if round(x, nd) == 0:
        x = 0.0
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def text(x, y, s, size=11, color=INK, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def page(svg: str, title: str) -> str:
    return (f'<title>{escape(title)}</title><style>body{{margin:0;background:{SURF}}}'
            f'svg{{display:block;font-family:{FONT}}}</style>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'role="img" aria-label="{escape(title)}">{svg}</svg>')


def nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    span = hi - lo
    step = 10 ** floor(log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    out, v = [], -(-lo // step) * step
    while v <= hi + 1e-12:
        out.append(round(v, 10))
        v += step
    return out


def beta_of(combo: str) -> float:
    if combo == "A":
        return 0.0
    m = re.search(r"\|beta([\d.]+)\|", combo)
    return float(m.group(1)) if m else np.nan


def load(tn2_dir: Path) -> pd.DataFrame:
    files = sorted(tn2_dir.glob("fusion_val_seed*.csv"))
    if len(files) != 3:
        raise SystemExit(f"Cần đủ 3 file fusion_val_seed*.csv trong {tn2_dir}, tìm thấy {len(files)}")
    parts = []
    for f in files:
        seed = int(re.search(r"seed(\d+)", f.name).group(1))
        d = pd.read_csv(f)
        a = d[d.config == "A"].iloc[0]
        d["J"] = (ALPHA * d["ndcg@10 dense"] / a["ndcg@10 dense"]
                  + (1 - ALPHA) * d["recall@100 sparse"] / a["recall@100 sparse"])
        parts.append(d[["combo", "config", "beta", "gamma", "lam", "k", *METRICS, "J"]].assign(seed=seed))
    df = pd.concat(parts, ignore_index=True)
    df["beta"] = df.combo.map(beta_of)
    return df


def pick(df: pd.DataFrame, crit: str) -> pd.Series:
    """Tổ hợp có giá trị tiêu chí trung bình qua seed cao nhất; hòa thì ưu tiên β nhỏ hơn."""
    m = df.groupby("combo")[[crit, *METRICS, "beta", "gamma", "lam", "k"]].mean()
    best = m[crit].max()
    tied = m[np.isclose(m[crit], best, rtol=0, atol=1e-12)]
    return tied.sort_values("beta").iloc[0].rename(crit).to_dict()


def fig_beta(curve: pd.DataFrame, chosen: dict[str, float]) -> str:
    panels = [("ndcg@10 all", "NDCG@10 toàn bộ", "a", 4),
              ("recall@100 sparse", "Recall@100 nhóm thưa", "b", 4),
              ("J", "J (α = 0,5)", "c", 3)]
    left, right, top, bottom, gap = 62, W - 14, 118, H - 46, 54
    pw = (right - left - 2 * gap) / 3
    out = [text(12, 22, "Ba chiến lược chọn β trên validation (trung bình 3 seed)", 14, weight=600),
           text(12, 39, "B: LightGCN + PPR, λ = 0; β = 0 là A: LightGCN.", 11, INK2),
           f'<circle cx="17" cy="56" r="4" fill="{S1}"/>' + text(25, 60, "đường β của B", 10, INK2),
           f'<circle cx="137" cy="56" r="7" fill="none" stroke="{S2}" stroke-width="2.5"/>'
           + text(150, 60, "β chiến lược chọn", 10, INK2)]
    for j, (col, label, s, nd) in enumerate(panels):
        x0 = left + j * (pw + gap)
        lo, hi = curve[col].min(), curve[col].max()
        pad = (hi - lo) * 0.15
        lo, hi = lo - pad, hi + pad
        def sx(b, x0=x0):
            return x0 + (np.log10(b + 0.1) - np.log10(0.1)) / (np.log10(4.1) - np.log10(0.1)) * pw

        def sy(v, lo=lo, hi=hi):
            return bottom - (v - lo) / (hi - lo) * (bottom - top)
        out.append(text(x0, top - 34, label, 11, INK, weight=600))
        for t in nice_ticks(lo, hi, 3):
            out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>')
            out.append(text(x0 - 6, sy(t) + 3.5, vn(t, nd), 10, INK2, "end"))
        for b in sorted(curve.beta):
            out.append(text(sx(b), bottom + 14, vn(b, 1) if b else "A", 9, INK2, "middle"))
        pts = " ".join(f"{sx(r.beta):.1f},{sy(r[col]):.1f}" for _, r in curve.sort_values("beta").iterrows())
        out.append(f'<polyline points="{pts}" fill="none" stroke="{S1}" stroke-width="2" stroke-linejoin="round"/>')
        for _, r in curve.iterrows():
            out.append(f'<circle cx="{sx(r.beta):.1f}" cy="{sy(r[col]):.1f}" r="3.5" fill="{S1}" stroke="{SURF}" '
                       f'stroke-width="1.5"><title>β = {vn(r.beta, 1)}: {vn(r[col], nd)}</title></circle>')
        b = chosen[s]
        v = float(curve.loc[curve.beta == b, col].iloc[0])
        out.append(f'<circle cx="{sx(b):.1f}" cy="{sy(v):.1f}" r="7" fill="none" stroke="{S2}" stroke-width="2.5">'
                   f'<title>Chiến lược ({s}) chọn β = {vn(b, 1)}: {vn(v, nd)}</title></circle>')
        if sx(b) > x0 + pw - 70:
            out.append(text(sx(b) - 6, sy(v) - 12, f"({s}) β = {vn(b, 1)}", 10, S2, "end", weight=600))
        else:
            out.append(text(sx(b) + 9, sy(v) - 9, f"({s}) β = {vn(b, 1)}", 10, S2, weight=600))
    return page("".join(out), "Hình 4. Ba chiến lược chọn β trên validation")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tn2_dir", type=Path, help="thư mục chứa fusion_val_seed*.csv, ví dụ results/thi_nghiem_2/tn2_val")
    ap.add_argument("--out", type=Path, default=Path("results/thi_nghiem_2/r02_chon_beta"))
    a = ap.parse_args()
    df = load(a.tn2_dir)
    a.out.mkdir(parents=True, exist_ok=True)

    # 1. Đường β của B (λ = 0), gồm β = 0 là A
    bcur = df[(df.config == "B") & (df.lam == 0)]
    acur = df[df.config == "A"]
    curve = (pd.concat([acur, bcur]).groupby("beta")[[*METRICS, "J"]].mean()
             .reset_index().sort_values("beta"))
    curve.to_csv(a.out / "duong_beta.csv", index=False)

    # 2. Mỗi chiến lược chọn β cho B-new và tổ hợp (β, γ, λ, k) cho E-new
    e_df = df[df.config == "E"]
    rows, summary = [], {}
    for s, (crit_name, crit) in STRATEGIES.items():
        b = pick(pd.concat([acur, bcur]), crit)
        e = pick(e_df, crit)
        rows.append({"chien_luoc": s, "tieu_chi": crit_name, "beta_chon": b["beta"], "diem_tieu_chi": b[crit],
                     **{m: b[m] for m in METRICS},
                     "combo_B_new": f"B|beta{b['beta']:g}|lam0",
                     "combo_E_new": f"E|beta{e['beta']:g}|gamma{e['gamma']:g}|"
                                    f"lam{e['lam']:g}|k{int(e['k'])}",
                     "beta_E_new": e["beta"], "gamma_E_new": e["gamma"], "lam_E_new": e["lam"], "k_E_new": e["k"],
                     "diem_E_new": e[crit]})
        summary[s] = {"tieu_chi": crit_name, "beta_B_new": float(b["beta"]), "beta_tai_mep_luoi": bool(b["beta"] == df.beta.max()),
                      "combo_B_new": rows[-1]["combo_B_new"], "combo_E_new": rows[-1]["combo_E_new"],
                      "diem_B_new": float(b[crit]), "diem_E_new": float(e[crit])}
    table = pd.DataFrame(rows)
    table.to_csv(a.out / "so_sanh_chien_luoc.csv", index=False)

    base = df[df.config == "A"].groupby("seed")[["ndcg@10 dense", "recall@100 sparse"]].first().mean().to_dict()
    meta = {"alpha": ALPHA, "betas": [float(x) for x in sorted(curve.beta)], "so_seed": int(df.seed.nunique()),
            "chuan_hoa_A": base, "quy_tac_hoa": "chon beta nho hon", "ket_qua": summary}
    (a.out / "tom_tat.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    chosen = {s: summary[s]["beta_B_new"] for s in STRATEGIES}
    (a.out / "hinh_beta.html").write_text(fig_beta(curve, chosen), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(curve.round(4).to_string(index=False))
    print(table.round(4).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
