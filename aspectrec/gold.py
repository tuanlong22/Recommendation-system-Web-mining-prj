"""Đọc nhãn gold và chấm Opinion Mining (mục 4.4 của đề xuất).

Định dạng nhãn (file gán nhãn, mỗi dòng một review): cột review_id và một cột cho mỗi khía cạnh, tên cột bắt
đầu bằng khóa khía cạnh (ví dụ "battery (Pin)"). Giá trị: "+" dương, "-" âm, "0" có nhắc nhưng trung tính,
để trống = không nhắc.

Chỉ số:
- Phát hiện khía cạnh: P/R/F1 trên các ô (review × khía cạnh) có nhắc.
- Bộ (khía cạnh, cảm xúc): P/R/F1, tính đúng khi cả khía cạnh và cảm xúc đều đúng.
- Cảm xúc trên các khía cạnh phát hiện đúng: macro-F1 trên 3 lớp.
- Cohen's kappa giữa hai người gán: phát hiện (2 lớp) và nhãn đầy đủ (4 lớp: không nhắc, +, -, 0).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .aspects import ASPECT_KEYS

CODES = {"+": "positive", "-": "negative", "0": "neutral"}
POLS = ("positive", "negative", "neutral")


def _norm(v) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip().replace("−", "-")
    if s in ("", "nan"):
        return None
    if s in ("+1", "1", "pos"):
        s = "+"
    elif s in ("-1", "neg"):
        s = "-"
    elif s in ("0.0", "neu"):
        s = "0"
    if s not in CODES:
        raise ValueError(f"Giá trị nhãn không hợp lệ: {v!r} (chỉ dùng +, -, 0 hoặc để trống)")
    return CODES[s]


def read_labels(path: str | Path) -> pd.DataFrame:
    """Trả về bảng dài (review_id, aspect, polarity) cho các ô có nhắc. Đọc .xlsx hoặc .csv."""
    p = Path(path)
    df = pd.read_excel(p, sheet_name=0, dtype=str) if p.suffix == ".xlsx" else pd.read_csv(p, dtype=str)
    cols = {c: c.split()[0].strip() for c in df.columns if c.split() and c.split()[0].strip() in ASPECT_KEYS}
    missing = set(ASPECT_KEYS) - set(cols.values())
    if missing:
        raise ValueError(f"{p.name}: thiếu cột khía cạnh {sorted(missing)}")
    rows = []
    for r in df.itertuples(index=False):
        rec = dict(zip(df.columns, r, strict=True))
        for c, a in cols.items():
            pol = _norm(rec[c])
            if pol:
                rows.append((str(rec["review_id"]), a, pol))
    return pd.DataFrame(rows, columns=["review_id", "aspect", "polarity"])


def labeled_ids(path: str | Path) -> list[str]:
    p = Path(path)
    df = pd.read_excel(p, sheet_name=0, dtype=str) if p.suffix == ".xlsx" else pd.read_csv(p, dtype=str)
    return df.review_id.astype(str).tolist()


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def score(gold: pd.DataFrame, pred: pd.DataFrame, review_ids, aspects=ASPECT_KEYS, polar_only: bool = False) -> dict:
    """gold/pred: bảng dài (review_id, aspect, polarity). Chỉ tính trên review_ids và các khía cạnh trong `aspects`.

    polar_only=True: bỏ nhãn trung tính ở cả hai phía (dùng cho Hu & Liu, vốn chỉ gán nhãn đặc trưng có ý kiến).
    """
    ids = set(map(str, review_ids))

    def prep(df):
        d = df[df.review_id.astype(str).isin(ids) & df.aspect.isin(aspects)]
        if polar_only:
            d = d[d.polarity != "neutral"]
        return {(str(r), a): p for r, a, p in zip(d.review_id, d.aspect, d.polarity, strict=True)}

    g, p = prep(gold), prep(pred)
    det = _prf(len(g.keys() & p.keys()), len(p.keys() - g.keys()), len(g.keys() - p.keys()))
    pair_tp = sum(g[k] == p[k] for k in g.keys() & p.keys())
    pair = _prf(pair_tp, len(p) - pair_tp, len(g) - pair_tp)
    common = list(g.keys() & p.keys())
    f1s = []
    for c in (("positive", "negative") if polar_only else POLS):
        tp = sum(g[k] == c and p[k] == c for k in common)
        fp = sum(g[k] != c and p[k] == c for k in common)
        fn = sum(g[k] == c and p[k] != c for k in common)
        f1s.append(_prf(tp, fp, fn)["F1"])
    per_aspect = {}
    for a in aspects:
        ga = {k for k in g if k[1] == a}
        pa = {k for k in p if k[1] == a}
        if ga or pa:
            per_aspect[a] = _prf(len(ga & pa), len(pa - ga), len(ga - pa))
    return {"n_reviews": len(ids), "n_gold": len(g), "n_pred": len(p), "detection": det, "pair": pair,
            "sentiment_macro_f1": sum(f1s) / len(f1s), "sentiment_n": len(common), "per_aspect": per_aspect}


def _kappa(a: list, b: list) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def kappa(gold_a: pd.DataFrame, gold_b: pd.DataFrame, review_ids, aspects=ASPECT_KEYS) -> dict:
    """Cohen's kappa trên mọi ô (review × khía cạnh) của các review cả hai cùng gán."""
    ma = {(str(r), a): p for r, a, p in zip(gold_a.review_id, gold_a.aspect, gold_a.polarity, strict=True)}
    mb = {(str(r), a): p for r, a, p in zip(gold_b.review_id, gold_b.aspect, gold_b.polarity, strict=True)}
    cells = [(str(r), a) for r in review_ids for a in aspects]
    la = [ma.get(c, "none") for c in cells]
    lb = [mb.get(c, "none") for c in cells]
    return {"n_reviews": len(review_ids), "n_cells": len(cells),
            "kappa_detection": _kappa([x != "none" for x in la], [x != "none" for x in lb]),
            "kappa_label": _kappa(la, lb),
            "agreement": sum(x == y for x, y in zip(la, lb, strict=True)) / len(cells) if cells else float("nan")}
