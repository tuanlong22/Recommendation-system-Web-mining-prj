"""Chạy thử app Streamlit không cần trình duyệt (smoke test)."""
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    from aspectrec import fake, schema

    tables, meta = fake.make(n_users=10, n_items=60, seed=2)
    schema.save(tables, meta, tmp_path)
    monkeypatch.setenv("ASPECTREC_ARTIFACTS", str(tmp_path))
    return AppTest.from_file(APP, default_timeout=60)


def chon_trang(at, ten):
    return at.sidebar.radio[0].set_value(ten).run()


def chon_nguoi_dung(at, user):
    return next(s for s in at.sidebar.selectbox if s.label == "Người dùng").set_value(user).run()


def test_app_renders_without_errors(app):
    at = app.run()
    assert not at.exception
    assert [s.value[0] for s in at.main.subheader] == list("①②③④⑤")
    assert any("dữ liệu giả" in w.value for w in at.sidebar.warning)
    assert not at.sidebar.error  # artifact hợp lệ


def test_every_page_renders(app):
    at = app.run()
    for p in at.sidebar.radio[0].options:
        chon_trang(at, p)
        assert not at.exception, p


def test_why_button_selects_item_and_resets_on_user_change(app):
    at = app.run()
    at.button[2].click().run()  # nút "Vì sao gợi ý?" của thẻ thứ 3
    assert not at.exception
    assert at.button[2].key == f"why_{at.session_state.chon_sp[1]}"
    assert any(m.value.startswith("**#3. ") for m in at.main.markdown)
    chon_nguoi_dung(at, "U0003")
    assert not at.exception
    assert at.session_state.chon_sp[0] == "U0003"
    assert any(m.value.startswith("**#1. ") for m in at.main.markdown)


def test_user_without_profile_uses_fallback(tmp_path, monkeypatch):
    from aspectrec import explain, fake, schema

    tables, meta = fake.make(n_users=10, n_items=60, seed=2)
    up = tables["user_profile"]
    schema.save({**tables, "user_profile": up[up.user_id != "U0003"]}, meta, tmp_path)
    monkeypatch.setenv("ASPECTREC_ARTIFACTS", str(tmp_path))
    at = chon_nguoi_dung(AppTest.from_file(APP, default_timeout=60).run(), "U0003")
    assert not at.exception
    assert explain.FALLBACK in [i.value for i in at.main.info]


def test_item_meta_names_and_missing_image(tmp_path, monkeypatch):
    from aspectrec import fake, schema

    tables, meta = fake.make(n_users=10, n_items=60, seed=2)
    ids = list(tables["items"].item_id[:-5])  # 5 sản phẩm cuối không có metadata
    im = pd.DataFrame({"item_id": ids, "title": [f"Ốp *lưng* [{i}] $9" for i in ids],
                       "image_url": [None if n % 2 else "https://example.com/a.jpg" for n in range(len(ids))],
                       "store": None})
    schema.save({**tables, "item_meta": im}, meta, tmp_path)
    monkeypatch.setenv("ASPECTREC_ARTIFACTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and not at.sidebar.error
    assert any(r"Ốp \*lưng\*" in m.value for m in at.main.markdown)
    assert not chon_trang(at, "So sánh mô hình").exception


def test_opinion_page(app):
    at = chon_trang(app.run(), "Opinion Mining")
    at.text_area[0].input("The screen is not bright and the battery died.").run()
    assert not at.exception
    table = at.dataframe[-2].value  # bảng kết quả Opinion Mining (bảng cuối là chi tiết lượt nhắc)
    assert {"Màn hình", "Pin"} <= set(table["Khía cạnh"])
