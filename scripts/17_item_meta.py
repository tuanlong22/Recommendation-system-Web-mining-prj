"""Lấy tên và ảnh sản phẩm cho demo từ metadata Amazon Reviews 2023 (T22).

Chạy:  python scripts/17_item_meta.py artifacts/demo
Đọc luồng file meta (khoảng 860 MB) qua mạng, không lưu xuống đĩa; chỉ giữ sản phẩm có trong items.csv.
Metadata chỉ dùng để hiển thị, mô hình không dùng.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
import urllib.request
from pathlib import Path

URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/"
       "meta_Cell_Phones_and_Accessories.jsonl.gz")
COLS = ["item_id", "title", "image_url", "store"]


def main_image(images: list[dict] | None) -> str:
    """Ảnh chính (variant MAIN) cỡ large; không có thì lấy ảnh large đầu tiên."""
    images = images or []
    for img in images:
        if img.get("variant") == "MAIN" and img.get("large"):
            return img["large"]
    return next((img["large"] for img in images if img.get("large")), "")


def main(art_dir: str, src: str = URL) -> int:
    art = Path(art_dir)
    with open(art / "items.csv", encoding="utf-8", newline="") as f:
        need = {r["item_id"] for r in csv.DictReader(f)}
    raw = urllib.request.urlopen(src) if src.startswith("http") else open(src, "rb")
    rows = []
    with gzip.open(raw, "rt", encoding="utf-8") as lines:
        for n, line in enumerate(lines, 1):
            m = json.loads(line)
            if m.get("parent_asin") in need and (m.get("title") or "").strip():
                rows.append({"item_id": m["parent_asin"], "title": " ".join(m["title"].split()),
                             "image_url": main_image(m.get("images")), "store": m.get("store") or ""})
            if n % 200_000 == 0:
                print(f"  đã đọc {n:,} dòng, khớp {len(rows):,}", flush=True)
    rows.sort(key=lambda r: r["item_id"])
    with open(art / "item_meta.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}/{len(need)} sản phẩm có tên; {sum(bool(r['image_url']) for r in rows)} có ảnh")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
