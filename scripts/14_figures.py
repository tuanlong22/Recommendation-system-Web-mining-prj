"""Vẽ hình cho báo cáo từ kết quả đã lưu (không cần GPU).

    python scripts/14_figures.py results/kaggle_2026-12-12

Ghi vào <thư mục>/figures/:
  hinh1_chenh_lech_test.html   ΔNDCG@10 toàn bộ và ΔRecall@100 nhóm thưa, kèm khoảng tin cậy 95% (bootstrap_test.csv)
  hinh2_danh_doi_beta.html     đánh đổi giữa NDCG@10 toàn bộ và số lượt trúng nhóm thưa trên validation
                               (fusion_val_all.csv)
Mỗi hình là SVG trong một trang HTML 400 px; chuyển sang PNG bằng trình duyệt headless (xem README).
Vị trí mọi điểm tính từ số liệu; không có số nào gõ tay.
"""
import argparse
from html import escape
from pathlib import Path

import pandas as pd

W, H = 400, 300
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e4e4e4", "#ffffff"
S1, S2 = "#257de0", "#f47230"  # slot 1, 2 của bảng màu chuẩn (đã chạy validate_palette.js)


def vn(x: float, nd: int = 1) -> str:
    if round(x, nd) == 0:
        x = 0.0  # tránh "−0"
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
    step = 10 ** __import__("math").floor(__import__("math").log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = -(-lo // step) * step
    out, v = [], start
    while v <= hi + 1e-12:
        out.append(round(v, 10))
        v += step
    return out


# ---------------------------------------------------------------------------------------------- hình 1
PAIRS = [("B − A", "thêm PPR"), ("C − B", "thêm nút khía cạnh"), ("D − A", "thêm S_Aspect"),
         ("D − D'", "cá nhân hóa so với Q(i)"), ("E − A", "đề xuất so với gốc")]


SUP_PAIRS = [("B@sparse − A", "B, β = 1, so với gốc"), ("E@sparse − A", "E, β = 1, so với gốc"),
             ("E@sparse − B@sparse", "thêm khía cạnh khi β = 1"), ("PPR − A", "PPR đứng riêng")]


def fig1(boot: pd.DataFrame, pairs=PAIRS, title="Chênh lệch trên tập test giữa các cấu hình",
         note="chứa 0 · nhóm thưa chỉ trúng 1–3 lượt", fig_title="Hình 1. Chênh lệch trên tập test giữa các cấu hình"
         ) -> str:
    panels = [("ndcg@10", "all", "ΔNDCG@10, toàn bộ"), ("recall@100", "sparse", "ΔRecall@100, nhóm thưa")]
    left, top, row_h, gap = 128, 78, 34 if len(pairs) > 4 else 40, 14
    pw = (W - left - 12 - gap) / 2
    out = [text(12, 22, title, 14, weight=600),
           text(12, 39, "Trung bình và khoảng tin cậy 95% (bootstrap 1.000 lần), đơn vị 10⁻⁴", 11, INK2)]
    for j, (met, grp, label) in enumerate(panels):
        x0 = left + j * (pw + gap)
        sub = boot[(boot.metric == met) & (boot.group == grp)].set_index("so sánh")
        rows = [sub.loc[p] for p, _ in pairs]
        lo = min(0.0, *(r.ci_low for r in rows)) * 1e4
        hi = max(0.0, *(r.ci_high for r in rows)) * 1e4
        pad = (hi - lo) * 0.08
        lo, hi = lo - pad, hi + pad
        def sx(v, x0=x0, lo=lo, hi=hi):
            return x0 + (v - lo) / (hi - lo) * pw
        out.append(text(x0, top - 14, label, 11, INK, weight=600))
        bottom = top + row_h * len(pairs) - 10
        for t in nice_ticks(lo, hi, 3):
            out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top - 6}" y2="{bottom}" stroke="{GRID}"/>')
            out.append(text(sx(t), bottom + 13, vn(t, 0 if abs(t) >= 1 or t == 0 else 1), 10, INK2, "middle"))
        out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{top - 6}" y2="{bottom}" stroke="{INK2}" '
                   f'stroke-dasharray="3 3"/>')
        for i, r in enumerate(rows):
            y = top + i * row_h + 8
            sig = bool(r["có ý nghĩa"])
            tip = (f"{pairs[i][0]} {label}: {vn(r.delta * 1e4, 2)} [{vn(r.ci_low * 1e4, 2)}; "
                   f"{vn(r.ci_high * 1e4, 2)}] ×10⁻⁴; lượt trúng {int(r['hits@10 x'])} so với {int(r['hits@10 y'])}")
            out.append(f'<g><title>{escape(tip)}</title>'
                       f'<line x1="{sx(r.ci_low * 1e4):.1f}" x2="{sx(r.ci_high * 1e4):.1f}" y1="{y}" y2="{y}" '
                       f'stroke="{S1}" stroke-width="2" stroke-linecap="round"/>'
                       f'<circle cx="{sx(r.delta * 1e4):.1f}" cy="{y}" r="4.5" fill="{S1 if sig else SURF}" '
                       f'stroke="{S1}" stroke-width="2"/></g>')
    for i, (p, why) in enumerate(pairs):
        y = top + i * row_h + 8
        out.append(text(12, y - 1, p.replace("'", "′").replace("@sparse", "*"), 11, INK, weight=600))
        out.append(text(12, y + 12, why, 10, INK2))
    ly = H - 16
    out.append(f'<circle cx="17" cy="{ly - 4}" r="4.5" fill="{S1}" stroke="{S1}" stroke-width="2"/>')
    out.append(text(27, ly, "khoảng không chứa 0", 10, INK2))
    out.append(f'<circle cx="137" cy="{ly - 4}" r="4.5" fill="{SURF}" stroke="{S1}" stroke-width="2"/>')
    out.append(text(147, ly, note, 10, INK2))
    return page("".join(out), fig_title)


# ---------------------------------------------------------------------------------------------- hình 2
def fig2(f: pd.DataFrame) -> str:
    X, Y = "ndcg@10 all", "hits@10 sparse"
    b = f[f.config == "B"].sort_values("beta")
    c = f[(f.config == "C") & (f.lam == 0.1)].sort_values("beta")
    a = f[f.config == "A"].iloc[0]
    ppr = f[(f.config == "PPR") & (f.lam == 0)].iloc[0]
    left, right, top, bottom = 44, W - 58, 96, H - 46
    xs = pd.concat([b[X], c[X], pd.Series([a[X], ppr[X]])])
    ys = pd.concat([b[Y], c[Y], pd.Series([a[Y], ppr[Y]])])
    xlo, xhi = xs.min() * 1e3 - 0.2, xs.max() * 1e3 + 0.2
    yhi = ys.max() + 3
    def sx(v):
        return left + (v * 1e3 - xlo) / (xhi - xlo) * (right - left)
    def sy(v):
        return bottom - v / yhi * (bottom - top)
    out = [text(12, 22, "NDCG@10 toàn bộ và lượt trúng nhóm thưa", 14, weight=600),
           text(12, 39, "Validation, 12.036 người dùng; mỗi điểm là một giá trị β (trọng số PPR)", 11, INK2)]
    # chú giải
    out.append(f'<circle cx="17" cy="54" r="4" fill="{S1}"/>' + text(25, 58, "B: LightGCN + PPR (λ = 0)", 10))
    out.append(f'<circle cx="178" cy="54" r="4" fill="{S2}"/>' + text(186, 58, "C: + nút khía cạnh (λ = 0,1)", 10))
    for t in nice_ticks(0, yhi, 4):
        out.append(f'<line x1="{left}" x2="{right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>')
        out.append(text(left - 6, sy(t) + 3.5, vn(t, 0), 10, INK2, "end"))
    for t in nice_ticks(xlo, xhi, 4):
        out.append(text(sx(t / 1e3), bottom + 14, vn(t / 1e3, 4), 10, INK2, "middle"))
    out.append(f'<line x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}" stroke="{INK2}"/>')
    out.append(text(right, bottom + 30, "NDCG@10 toàn bộ →", 10, INK2, "end"))
    out.append(text(left - 34, top - 12, "lượt trúng top-10, nhóm thưa", 10, INK2))
    for df, col, name in ((c, S2, "C"), (b, S1, "B")):
        pts = " ".join(f"{sx(r[X]):.1f},{sy(r[Y]):.1f}" for _, r in df.iterrows())
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        for _, r in df.iterrows():
            tip = f"{name}, β = {vn(r.beta, 1)}: NDCG@10 {vn(r[X], 4)}, trúng {int(r[Y])} lượt nhóm thưa"
            out.append(f'<g><title>{escape(tip)}</title><circle cx="{sx(r[X]):.1f}" cy="{sy(r[Y]):.1f}" r="4.5" '
                       f'fill="{col}" stroke="{SURF}" stroke-width="2"/></g>')
    for _, r in b.iterrows():  # nhãn β cho đường B
        if r.beta in (0.1, 1.0, 0.5):
            out.append(text(sx(r[X]) + 8, sy(r[Y]) + 4, f"β = {vn(r.beta, 1)}", 10, INK2))
    for r, name, dx, anchor in ((a, "A: LightGCN", -9, "end"), (ppr, "PPR đứng riêng", 9, "start")):
        tip = f"{name}: NDCG@10 {vn(r[X], 4)}, trúng {int(r[Y])} lượt nhóm thưa"
        out.append(f'<g><title>{escape(tip)}</title><rect x="{sx(r[X]) - 4.5:.1f}" y="{sy(r[Y]) - 4.5:.1f}" '
                   f'width="9" height="9" fill="{INK2}" stroke="{SURF}" stroke-width="2"/></g>')
        out.append(text(sx(r[X]) + dx, sy(r[Y]) + 4, name, 10, INK, anchor))
    return page("".join(out), "Hình 2. Đánh đổi theo β trên validation")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    d = ap.parse_args().results
    out = d / "figures"
    out.mkdir(exist_ok=True)
    (out / "hinh1_chenh_lech_test.html").write_text(fig1(pd.read_csv(d / "bootstrap_test.csv")), encoding="utf-8")
    (out / "hinh2_danh_doi_beta.html").write_text(fig2(pd.read_csv(d / "fusion_val_all.csv")), encoding="utf-8")
    sup = d / "bo_sung" / "bootstrap_bo_sung.csv"
    if sup.exists():
        (out / "hinh3_bo_sung_beta_lon.html").write_text(fig1(
            pd.read_csv(sup), SUP_PAIRS, "Chọn β theo nhóm thưa, trên tập test",
            "chứa 0 · * = tham số chọn theo nhóm thưa", "Hình 3. Phân tích bổ sung trên tập test"), encoding="utf-8")
    print("Đã ghi", sorted(p.name for p in out.glob("*.html")))


if __name__ == "__main__":
    main()
