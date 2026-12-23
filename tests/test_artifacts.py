"""Dữ liệu giả phải đúng hợp đồng schema; validate phải bắt được lỗi rò rỉ và lỗi định dạng."""
from pathlib import Path

import pandas as pd
import pytest

from aspectrec import fake, schema

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def fake_tables():
    return fake.make(n_users=12, n_items=80, seed=1)


def test_fake_is_valid(fake_tables):
    tables, meta = fake_tables
    assert schema.validate(tables, meta) == []
    assert {"A", "E", "D'"} <= set(tables["recs"].model)
    assert (tables["items"].group == "sparse").mean() > 0.5


def test_roundtrip_csv(fake_tables, tmp_path):
    tables, meta = fake_tables
    schema.save(tables, meta, tmp_path)
    t2, m2 = schema.load(tmp_path)
    assert schema.validate(t2, m2) == []
    assert schema.main([str(tmp_path)]) == 0


def test_detects_recommending_train_items(fake_tables):
    tables, meta = fake_tables
    t = dict(tables)
    h = t["history"].iloc[0]
    recs = t["recs"].copy()
    idx = recs.index[(recs.model == "E") & (recs.user_id == h.user_id)][0]
    recs.loc[idx, "item_id"] = h.item_id
    t["recs"] = recs
    assert any("đã tương tác" in e for e in schema.validate(t, meta))


def test_detects_future_reviews(fake_tables):
    tables, meta = fake_tables
    t = dict(tables)
    ra = t["review_aspects"].copy()
    ra.loc[ra.index[0], "timestamp"] = ra.timestamp.max() + (ra.timestamp.max() - ra.timestamp.min())
    t["review_aspects"] = ra
    assert any("rò rỉ" in e for e in schema.validate(t, meta))


def test_detects_missing_table(fake_tables):
    tables, meta = fake_tables
    t = {k: v for k, v in tables.items() if k != "recs"}
    assert "thiếu bảng recs" in schema.validate(t, meta)


def item_meta(ids):
    return pd.DataFrame({"item_id": ids, "title": [f"Tên {i}" for i in ids], "image_url": None, "store": None})


def test_item_meta_is_optional(fake_tables, tmp_path):
    tables, meta = fake_tables
    assert "item_meta" not in tables
    assert schema.validate(tables, meta) == []
    t = {**tables, "item_meta": item_meta(list(tables["items"].item_id[:5]))}
    assert schema.validate(t, meta) == []
    schema.save(t, meta, tmp_path)  # cột ảnh trống vẫn hợp lệ sau khi đọc lại từ CSV
    assert schema.validate(*schema.load(tmp_path)) == []


def test_detects_bad_item_meta(fake_tables):
    tables, meta = fake_tables
    known = tables["items"].item_id.iloc[0]
    assert any("không thuộc items" in e for e in
               schema.validate({**tables, "item_meta": item_meta([known, "ASIN_LA"])}, meta))
    assert any("bị trùng" in e for e in
               schema.validate({**tables, "item_meta": item_meta([known, known])}, meta))


@pytest.mark.skipif(not (ROOT / "artifacts" / "demo" / "meta.json").exists(), reason="chưa có artifact thật")
def test_committed_demo_artifacts_are_valid():
    tables, meta = schema.load(ROOT / "artifacts" / "demo")
    assert schema.validate(tables, meta) == []
