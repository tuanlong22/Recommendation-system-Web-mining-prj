"""Chạy thử app Streamlit không cần trình duyệt (smoke test)."""
from pathlib import Path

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


def test_app_renders_without_errors(app):
    at = app.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("dữ liệu giả" in w.value for w in at.sidebar.warning)
    assert not at.sidebar.error  # artifact hợp lệ


def test_switch_user_and_opinion_tab(app):
    at = app.run()
    at.sidebar.selectbox[0].set_value("U0003").run()
    assert not at.exception
    at.text_area[0].input("The screen is not bright and the battery died.").run()
    assert not at.exception
    table = at.dataframe[-2].value  # bảng kết quả Opinion Mining (bảng cuối là chi tiết lượt nhắc)
    assert {"Màn hình", "Pin"} <= set(table["Khía cạnh"])
