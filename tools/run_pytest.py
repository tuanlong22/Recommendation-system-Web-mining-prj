"""Chạy pytest trên máy có Windows Application Control (xem README).

Dùng: python -X utf8 tools/run_pytest.py [tham số của pytest]
Gói thuần Python (pytest, streamlit...) lấy từ .venv; pandas, numpy dùng bản cài sẵn của máy.
"""
import sys

sys.path.append(".venv/Lib/site-packages")

import pytest  # noqa: E402

sys.exit(pytest.main(sys.argv[1:]))
