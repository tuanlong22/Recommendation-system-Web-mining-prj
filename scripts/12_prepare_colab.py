"""Đóng gói mọi thứ cần cho Colab/Kaggle thành MỘT file zip: mã nguồn + dữ liệu đã chuẩn bị.

Dùng: python scripts/12_prepare_colab.py data/w18_all_end0331 [--out build/aspectrec_colab.zip]

Cần chạy scripts/07 trước (review_aspects.pkl của review train, cùng phiên bản luật với mã nguồn).
Script KHÔNG chạy lại 07 (07 ghi đè feature_candidates.csv đã gán tay).

Nội dung zip:
  code/        aspectrec/, scripts/11_train_cf.py, notebooks/, tests/, resources/, pyproject.toml, requirements*.txt
  data/        interactions_{train,val,test}.csv.gz
  data/stage_val/   user_aspect.csv.gz, item_aspect.csv.gz           (hồ sơ dựng từ review train)
  data/stage_test/  user_aspect.csv.gz, item_aspect.csv.gz, review_aspects.csv.gz  (dựng từ review train + val)
  data/stage_test2/ như stage_test, dựng từ review train + val + test; chỉ có khi đã chạy scripts/15_make_test2.py
  manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aspectrec import cfdata, opinion, stageio  # noqa: E402
from aspectrec.aspects import LEXICON_VERSION  # noqa: E402

RA_COLS = ["review_id", "user_id", "item_id", "timestamp", "aspect", "polarity", "score", "evidence"]
CODE = ["aspectrec", "scripts/11_train_cf.py", "scripts/11a_export_colab.py", "notebooks", "tests", "resources",
        "pyproject.toml", "requirements.txt", "requirements-dev.txt", "requirements-train.txt"]


def work(chunk):
    pol = opinion.load_lexicon()
    rows = []
    for rid, uid, iid, ts, title, text in chunk:
        doc = f"{title}.\n{text}" if title else text
        for o in opinion.analyze(doc, pol).opinions:
            rows.append((rid, uid, iid, ts, o.aspect, o.polarity, o.score, o.evidence))
    return rows


def mine(rv: pd.DataFrame, workers: int) -> pd.DataFrame:
    recs = list(zip(rv.review_id, rv.user_id, rv.parent_asin, rv.ts, rv.title.fillna(""), rv.text.fillna(""),
                    strict=True))
    chunks = [recs[i:i + 2000] for i in range(0, len(recs), 2000)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(work, chunks):
            rows += r
    return pd.DataFrame(rows, columns=RA_COLS)


def write_stage(d: Path, ra: pd.DataFrame, reviews: pd.DataFrame, cutoff_ms: int, with_ra: bool) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    if (ra.timestamp >= pd.to_datetime(cutoff_ms, unit="ms")).any():
        raise SystemExit(f"Rò rỉ: {d.name} có review không sớm hơn mốc chia")
    ua, ia = stageio.aspect_tables(ra, reviews.groupby("user_id").size())
    ua.to_csv(d / "user_aspect.csv.gz", index=False)
    ia.to_csv(d / "item_aspect.csv.gz", index=False)
    if with_ra:
        ra.assign(timestamp=ra.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%S"))[RA_COLS].to_csv(
            d / "review_aspects.csv.gz", index=False)
    return {"n_reviews": len(reviews), "n_review_aspect_rows": len(ra), "n_users_profile": int(ua.user_id.nunique()),
            "n_items_profile": int(ia.item_id.nunique())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir")
    ap.add_argument("--out", default="build/aspectrec_colab.zip")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sd = Path(a.split_dir)
    t0 = time.time()
    stats = json.loads((sd / "opinion" / "stats.json").read_text(encoding="utf-8"))
    if stats.get("lexicon_version") != LEXICON_VERSION:
        raise SystemExit(f"review_aspects.pkl là luật {stats.get('lexicon_version')}, mã nguồn là {LEXICON_VERSION}: "
                         "chạy lại scripts/07 trước (nhớ sao lưu feature_candidates.csv).")
    stage = Path("build/colab_stage")
    data_dir = stage / "data"
    cfdata.export_csv(sd, data_dir)
    cut_val = int(cfdata.read_split(sd, "val").timestamp.min())
    cut_test = int(cfdata.read_split(sd, "test").timestamp.min())
    has_t2 = (sd / "interactions_test2.pkl").exists()

    rv = pd.read_pickle(sd / "reviews_sample.pkl")
    tr_rv = rv[rv.split == "train"].reset_index(drop=True)
    va_rv = rv[rv.split == "val"].reset_index(drop=True)
    ra_tr = pd.read_pickle(sd / "opinion" / "review_aspects.pkl")[RA_COLS]
    print(f"Review train: {len(tr_rv):,} ({len(ra_tr):,} dòng khía cạnh, luật {LEXICON_VERSION})", flush=True)

    va_rv["review_id"] = "V" + va_rv.index.astype(str).str.zfill(6)
    va_rv["ts"] = pd.to_datetime(va_rv.timestamp, unit="ms")
    ra_va = mine(va_rv, a.workers)
    print(f"Review validation: {len(va_rv):,} ({len(ra_va):,} dòng khía cạnh) · {time.time() - t0:.0f}s", flush=True)
    if has_t2:
        te_rv = rv[rv.split == "test"].reset_index(drop=True)
        te_rv["review_id"] = "T" + te_rv.index.astype(str).str.zfill(6)
        te_rv["ts"] = pd.to_datetime(te_rv.timestamp, unit="ms")
        ra_te = mine(te_rv, a.workers)
        print(f"Review test: {len(te_rv):,} ({len(ra_te):,} dòng khía cạnh) · {time.time() - t0:.0f}s", flush=True)

    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "lexicon_version": LEXICON_VERSION,
        "split_dir": sd.name, "cutoff_val_ms": cut_val, "cutoff_test_ms": cut_test,
        "stage_val": write_stage(data_dir / "stage_val", ra_tr, tr_rv, cut_val, with_ra=False),
        "stage_test": write_stage(data_dir / "stage_test", pd.concat([ra_tr, ra_va], ignore_index=True),
                                  pd.concat([tr_rv, va_rv], ignore_index=True), cut_test, with_ra=True),
    }
    if has_t2:
        cut_t2 = int(cfdata.read_split(sd, "test2").timestamp.min())
        manifest["cutoff_test2_ms"] = cut_t2
        manifest["stage_test2"] = write_stage(
            data_dir / "stage_test2", pd.concat([ra_tr, ra_va, ra_te], ignore_index=True),
            pd.concat([tr_rv, va_rv, te_rv], ignore_index=True), cut_t2, with_ra=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in CODE:
            p = ROOT / item
            files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
            for f in files:
                z.write(f, Path("code") / f.relative_to(ROOT))
        for f in data_dir.rglob("*"):
            if f.is_file():
                z.write(f, Path("data") / f.relative_to(data_dir))
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Xong sau {time.time() - t0:.0f}s: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
