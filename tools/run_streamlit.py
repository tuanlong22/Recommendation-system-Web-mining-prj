"""Chạy demo trên máy có Windows Application Control (xem README).

Dùng: python -X utf8 tools/run_streamlit.py   ->  http://localhost:8765 (chỉ máy này truy cập được)
"""
import sys

sys.path.append(".venv/Lib/site-packages")

from streamlit.web import cli  # noqa: E402

sys.argv = ["streamlit", "run", "demo/app.py", "--server.port=8765", "--server.address=localhost",
            "--server.headless=true"]
sys.exit(cli.main())
