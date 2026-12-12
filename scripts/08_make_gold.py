"""Lấy mẫu 100 review train làm tập gold cho Opinion Mining (mục 4.4) và tạo file gán nhãn.

- Phân tầng theo số sao: 20 review mỗi mức 1–5, để không lệch về review 5 sao.
- Chỉ lấy review dài 10–150 từ (sau khi bỏ HTML) để gán nhãn trong thời gian hợp lý.
- Mỗi mức sao: 6 dev + 14 test -> dev 30, test 70.
- 50 review gán chung (mỗi mức sao 3 dev + 7 test) để tính Cohen's kappa.
- review_id trùng với review_id trong opinion/review_aspects.pkl (script 07).

Đầu ra (thư mục gold/ ở gốc repo, được commit):
  gold_reviews.csv      thông tin review (có số sao; người gán KHÔNG xem file này khi gán)
  nhan_A.xlsx           100 review cho người gán A (có ô chọn +, -, 0)
  nhan_B.xlsx           50 review gán chung cho người gán B
Dùng: python scripts/08_make_gold.py data/w18_all_end0331 gold [--seed 42]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aspectrec.aspects import ASPECT_KEYS, ASPECTS  # noqa: E402
from aspectrec.opinion import clean  # noqa: E402

PER_STAR, DEV_PER_STAR, OVERLAP_DEV, OVERLAP_TEST = 20, 6, 3, 7


def write_xlsx(df: pd.DataFrame, path: Path, who: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "gan_nhan"
    asp_cols = [f"{a} ({ASPECTS[a]})" for a in ASPECT_KEYS]
    header = ["review_id", "tap", "title", "text"] + asp_cols + ["ghi_chu"]
    ws.append(header)
    for r in df.itertuples(index=False):
        ws.append([r.review_id, r.split, r.title, r.text] + [""] * len(ASPECT_KEYS) + [""])
    bold = Font(bold=True)
    fill = PatternFill("solid", fgColor="CCE3FD")
    for c in ws[1]:
        c.font, c.alignment = bold, Alignment(wrap_text=True, vertical="top")
    for c in ws[1][4:4 + len(ASPECT_KEYS)]:
        c.fill = fill
    widths = {"A": 10, "B": 6, "C": 30, "D": 90}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for i in range(len(ASPECT_KEYS)):
        ws.column_dimensions[ws.cell(1, 5 + i).column_letter].width = 11
    ws.column_dimensions[ws.cell(1, len(header)).column_letter].width = 30
    for row in ws.iter_rows(min_row=2):
        for c in row[2:4]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    first = ws.cell(2, 5).coordinate
    last = ws.cell(len(df) + 1, 4 + len(ASPECT_KEYS)).coordinate
    dv = DataValidation(type="list", formula1='"+,-,0"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Nhãn không hợp lệ", error="Chỉ dùng +, - hoặc 0. Để trống nếu không nhắc.")
    dv.add(f"{first}:{last}")
    ws.add_data_validation(dv)
    ws.freeze_panes = "E2"
    info = wb.create_sheet("doc_truoc")
    for line in [
        f"Người gán: {who}. Đọc gold/HUONG_DAN_GAN_NHAN.md trước khi gán.",
        "Mỗi ô khía cạnh: + (khen), - (chê), 0 (có nhắc nhưng không khen chê), để trống = không nhắc.",
        "Không nhìn số sao. Không sửa cột review_id. Gán xong lưu lại đúng tên file.",
    ]:
        info.append([line])
    info.column_dimensions["A"].width = 110
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    sd, out = Path(a.split_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rv = pd.read_pickle(sd / "reviews_sample.pkl")
    rv = rv[rv.split == "train"].reset_index(drop=True)
    rv["review_id"] = "R" + rv.index.astype(str).str.zfill(6)  # giống script 07
    tr = pd.read_pickle(sd / "interactions_train.pkl")[["user_id", "parent_asin", "rating"]]
    rv = rv.merge(tr.drop_duplicates(["user_id", "parent_asin"]), on=["user_id", "parent_asin"], how="left")
    rv["title"] = rv.title.fillna("").map(clean).str.strip()
    rv["text"] = rv.text.fillna("").map(clean).str.strip()
    rv["n_words"] = (rv.title + " " + rv.text).str.split().str.len()
    pool = rv[(rv.n_words >= 10) & (rv.n_words <= 150) & rv.rating.between(1, 5)]

    rng = np.random.default_rng(a.seed)
    parts = []
    for star in range(1, 6):
        s = pool[pool.rating == star]
        pick = s.iloc[rng.choice(len(s), PER_STAR, replace=False)].copy()
        pick["split"] = ["dev"] * DEV_PER_STAR + ["test"] * (PER_STAR - DEV_PER_STAR)
        pick["overlap"] = ([True] * OVERLAP_DEV + [False] * (DEV_PER_STAR - OVERLAP_DEV)
                           + [True] * OVERLAP_TEST + [False] * (PER_STAR - DEV_PER_STAR - OVERLAP_TEST))
        parts.append(pick)
    gold = pd.concat(parts)
    gold = gold.iloc[rng.permutation(len(gold))].reset_index(drop=True)  # trộn để người gán không đoán được số sao
    cols = ["review_id", "split", "overlap", "rating", "user_id", "parent_asin", "n_words", "title", "text"]
    gold[cols].to_csv(out / "gold_reviews.csv", index=False, encoding="utf-8-sig")
    write_xlsx(gold, out / "nhan_A.xlsx", "A (gán cả 100 review)")
    write_xlsx(gold[gold.overlap], out / "nhan_B.xlsx", "B (gán 50 review chung để tính kappa)")
    print(f"Đã ghi {out}: {len(gold)} review (dev {int((gold.split == 'dev').sum())}, "
          f"test {int((gold.split == 'test').sum())}), {int(gold.overlap.sum())} review gán chung")
    print(gold.groupby(["rating", "split"]).size().unstack().to_string())
    print(f"Số từ trung bình: {gold.n_words.mean():.0f} -> ước khoảng {gold.n_words.sum() / 200 + len(gold) * 0.5:.0f} phút "
          "cho 100 review (đọc 200 từ/phút + 30 giây gán mỗi review)")


if __name__ == "__main__":
    main()
