"""Xuất interactions_{train,val,test}.csv.gz (3 cột: user_id, parent_asin, timestamp) để mang lên Colab.

Dùng: python scripts/11a_export_colab.py data/w18_all_end0331 [thư_mục_ra]

Không mang file .pkl lên Colab: pickle tạo bằng pandas 3 có thể không đọc được bằng pandas 2.
Ba file csv.gz tổng cộng vài MB; đặt chúng vào Google Drive rồi trỏ notebook tới thư mục đó.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aspectrec.cfdata import export_csv  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in export_csv(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None):
        print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")
