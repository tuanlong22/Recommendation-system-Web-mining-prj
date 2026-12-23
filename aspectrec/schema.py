"""Hợp đồng dữ liệu giữa pipeline và demo ("schema chốt ngày 1", mục 11–12 của đề xuất).

Một thư mục artifact gồm meta.json và các bảng dưới đây, mỗi bảng là <tên>.parquet hoặc <tên>.csv.
Demo chỉ đọc thư mục này, không chạy mô hình.

Kiểm tra:  python -m aspectrec.schema <thư_mục>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .aspects import ASPECT_KEYS

# Tên bảng -> {cột: kiểu}. Kiểu: str | int | float | datetime. Cột có dấu ? được phép thiếu giá trị.
TABLES: dict[str, dict[str, str]] = {
    "users": {"user_id": "str", "n_train": "int"},
    "items": {"item_id": "str", "title": "str", "n_train": "int", "group": "str"},
    "history": {"user_id": "str", "item_id": "str", "timestamp": "datetime", "rating": "int"},
    "review_aspects": {
        "review_id": "str", "user_id": "str", "item_id": "str", "timestamp": "datetime",
        "aspect": "str", "polarity": "str", "score": "float", "evidence": "str",
    },
    "user_profile": {"user_id": "str", "aspect": "str", "w": "float"},
    "item_profile": {"item_id": "str", "aspect": "str", "n_pos": "int", "n_neg": "int", "n_neu": "int", "s": "float"},
    "recs": {
        "model": "str", "user_id": "str", "rank": "int", "item_id": "str", "score": "float",
        "c_lightgcn?": "float", "c_ppr?": "float", "c_aspect?": "float", "c_quality?": "float",
    },
}
OPTIONAL_TABLES: dict[str, dict[str, str]] = {
    "metrics": {"model": "str", "group": "str", "metric": "str", "value": "float",
                "ci_low?": "float", "ci_high?": "float", "n_users": "int"},
    # Tên và ảnh để hiển thị trong demo (scripts/17_item_meta.py); mô hình không dùng
    "item_meta": {"item_id": "str", "title": "str", "image_url?": "str", "store?": "str"},
}
CONTRIB_COLS = ["c_lightgcn", "c_ppr", "c_aspect", "c_quality"]
MODELS = {  # mục 7.1 và 7.3
    "POP": "Popularity", "BPR": "BPR-MF", "A": "LightGCN", "B": "LightGCN + PPR (λ=0)",
    "C": "LightGCN + PPR (có khía cạnh)", "D": "LightGCN + Aspect", "D'": "LightGCN + Q(i)",
    "E": "LightGCN + PPR + Aspect (đề xuất)",
}
GROUPS = ("sparse", "dense")


def _cols(spec: dict[str, str]) -> dict[str, tuple[str, bool]]:
    return {c.rstrip("?"): (t, c.endswith("?")) for c, t in spec.items()}


def _coerce(df: pd.DataFrame, spec: dict[str, str]) -> pd.DataFrame:
    for c, (t, _) in _cols(spec).items():
        if c not in df.columns:
            continue
        if t == "str":
            df[c] = df[c].astype("string")
        elif t == "int":
            df[c] = pd.to_numeric(df[c]).astype("Int64")
        elif t == "float":
            df[c] = pd.to_numeric(df[c]).astype(float)
        elif t == "datetime":
            df[c] = pd.to_datetime(df[c])
    return df


def _read(path_stem: Path) -> pd.DataFrame | None:
    pq, csv = path_stem.with_suffix(".parquet"), path_stem.with_suffix(".csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv, keep_default_na=True)
    return None


def load(directory: str | Path) -> tuple[dict[str, pd.DataFrame], dict]:
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    tables = {}
    for name, spec in {**TABLES, **OPTIONAL_TABLES}.items():
        df = _read(d / name)
        if df is not None:
            tables[name] = _coerce(df, spec)
    return tables, meta


def save(tables: dict[str, pd.DataFrame], meta: dict, directory: str | Path, fmt: str = "csv") -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if fmt == "parquet":
            df.to_parquet(d / f"{name}.parquet", index=False)
        else:
            df.to_csv(d / f"{name}.csv", index=False)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def validate(tables: dict[str, pd.DataFrame], meta: dict) -> list[str]:
    """Trả về danh sách lỗi (rỗng = hợp lệ)."""
    err: list[str] = []
    for name, spec in {**TABLES, **OPTIONAL_TABLES}.items():
        if name not in tables:
            if name in TABLES:
                err.append(f"thiếu bảng {name}")
            continue
        df = tables[name]
        for c, (_, nullable) in _cols(spec).items():
            if c not in df.columns:
                err.append(f"{name}: thiếu cột {c}")
            elif not nullable and df[c].isna().any():
                err.append(f"{name}.{c}: có {int(df[c].isna().sum())} giá trị rỗng")
    if err:
        return err

    users, items, hist = tables["users"], tables["items"], tables["history"]
    ra, up, ip, recs = tables["review_aspects"], tables["user_profile"], tables["item_profile"], tables["recs"]
    item_ids, user_ids = set(items.item_id), set(users.user_id)

    def check(cond: bool, msg: str):
        if not cond:
            err.append(msg)

    check(users.user_id.is_unique, "users.user_id bị trùng")
    check(items.item_id.is_unique, "items.item_id bị trùng")
    check(set(items.group) <= set(GROUPS), f"items.group chỉ được là {GROUPS}")
    check((items.n_train >= 1).all(), "items.n_train phải >= 1 (sản phẩm có trong train)")
    exp_group = np.where(items.n_train <= 5, "sparse", "dense")
    check((items.group.to_numpy() == exp_group).all(), "items.group không khớp n_train (thưa = 1–5, dày > 5)")
    for name, df in (("review_aspects", ra), ("user_profile", up), ("item_profile", ip)):
        bad = set(df.aspect) - set(ASPECT_KEYS)
        check(not bad, f"{name}.aspect có khía cạnh lạ: {sorted(bad)[:5]}")
    check(set(ra.polarity) <= {"positive", "negative", "neutral"}, "review_aspects.polarity sai giá trị")
    check(set(hist.user_id) <= user_ids, "history có user_id không thuộc users")
    check(set(hist.item_id) <= item_ids, "history có item_id không thuộc items")

    if len(up):
        check((up.w >= 0).all(), "user_profile.w phải >= 0")
        sums = up.groupby("user_id").w.sum()
        check(np.allclose(sums, 1.0, atol=1e-6), "user_profile.w phải có tổng 1 cho mỗi người dùng")
    if len(ip):
        check(((ip.s > -1) & (ip.s < 1)).all(), "item_profile.s phải nằm trong (−1, 1)")
        k = meta.get("params", {}).get("k")
        if k is not None:
            exp = (ip.n_pos - ip.n_neg) / (ip.n_pos + ip.n_neg + ip.n_neu + k)
            check(np.allclose(ip.s, exp.astype(float), atol=1e-6), f"item_profile.s không khớp công thức với k = {k}")

    # Chống rò rỉ (mục 3.5): mọi review và lịch sử phải trước mốc kết thúc train
    train_end = meta.get("train_end")
    if train_end:
        te = pd.Timestamp(train_end)
        check((ra.timestamp < te).all(), f"review_aspects có review từ {train_end} trở đi (rò rỉ)")
        check((hist.timestamp < te).all(), f"history có tương tác từ {train_end} trở đi (rò rỉ)")

    check(set(recs.model) <= set(MODELS), f"recs.model chỉ được là {list(MODELS)}")
    check(set(recs.user_id) <= user_ids, "recs có user_id không thuộc users")
    check(set(recs.item_id) <= item_ids, "recs có item_id không thuộc items")
    dup = recs.duplicated(["model", "user_id", "rank"]).any() or recs.duplicated(["model", "user_id", "item_id"]).any()
    check(not dup, "recs: trùng (model, user_id, rank) hoặc (model, user_id, item_id)")
    ranks_ok = recs.groupby(["model", "user_id"])["rank"].apply(lambda r: sorted(r) == list(range(1, len(r) + 1)))
    check(bool(ranks_ok.all()), "recs.rank phải liên tục từ 1 cho mỗi (model, user_id)")
    seen = set(zip(hist.user_id, hist.item_id, strict=False))
    leak = sum((u, i) in seen for u, i in zip(recs.user_id, recs.item_id, strict=False))
    check(leak == 0, f"recs chứa {leak} sản phẩm người dùng đã tương tác trong train")
    has_c = recs[CONTRIB_COLS].notna().any(axis=1)
    if has_c.any():
        sub = recs[has_c]
        check(np.allclose(sub[CONTRIB_COLS].fillna(0).sum(axis=1), sub.score, atol=1e-4),
              "recs: score phải bằng tổng các cột c_* (đóng góp đã nhân trọng số)")
    for m in ("A", "E"):
        check(m in set(recs.model), f"recs thiếu mô hình {m} (demo cần A và E để so sánh)")

    im = tables.get("item_meta")
    if im is not None:
        check(im.item_id.is_unique, "item_meta.item_id bị trùng")
        check(set(im.item_id) <= item_ids, "item_meta có item_id không thuộc items")
    return err


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print("Dùng: python -m aspectrec.schema <thư_mục_artifact>")
        return 2
    tables, meta = load(argv[0])
    errors = validate(tables, meta)
    for e in errors:
        print("LỖI:", e)
    if not errors:
        n = {k: len(v) for k, v in tables.items()}
        print(f"Hợp lệ: {argv[0]} {n} {'(dữ liệu giả)' if meta.get('is_fake') else ''}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
