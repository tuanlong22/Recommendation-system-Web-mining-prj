"""Chấm 30 lời giải thích của hệ thống E (mục 8.4).

Bước 1, tạo file chấm cho hai người (mỗi người một file, chấm độc lập):
    python scripts/13_explanations.py make <cham_loi_giai_thich.csv> <thư mục ra>
    -> cham_giai_thich_A.xlsx, cham_giai_thich_B.xlsx

Bước 2, sau khi chấm xong:
    python scripts/13_explanations.py score <thư mục chứa hai file xlsx>
    -> tỷ lệ đúng theo từng tiêu chí, từng người, tỷ lệ cả hai cùng chấm đúng, kappa

Hai tiêu chí cho mỗi gợi ý (mục 8.4):
  bang_chung_dung  câu bằng chứng có thật sự nói tốt về khía cạnh được nêu không (1/0)
  dung_so_thich    khía cạnh đó có đúng là điều người dùng từng nhắc tới không (1/0)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aspectrec.gold import _kappa  # noqa: E402

CRITERIA = ["bang_chung_dung", "dung_so_thich"]
SHOW = ["stt", "khia_canh", "cau_cua_nguoi_dung", "cau_bang_chung_san_pham", "loi_giai_thich"]
WIDTH = {"stt": 5, "khia_canh": 13, "cau_cua_nguoi_dung": 60, "cau_bang_chung_san_pham": 60,
         "loi_giai_thich": 45, "bang_chung_dung": 16, "dung_so_thich": 15, "ghi_chu": 30}
GUIDE = [
    "Mỗi dòng là một gợi ý của hệ thống E kèm lời giải thích. Chấm độc lập, không trao đổi với người kia.",
    "bang_chung_dung: 1 nếu câu bằng chứng của sản phẩm thật sự KHEN khía cạnh được nêu; 0 nếu nói về khía cạnh "
    "khác, chê, trung tính, hoặc không liên quan tới sản phẩm.",
    "dung_so_thich: 1 nếu câu của người dùng cho thấy họ thật sự quan tâm tới khía cạnh đó (khen hay chê đều được); "
    "0 nếu hệ thống hiểu sai khía cạnh trong câu của người dùng.",
    "Không chắc thì vẫn chọn 0 hoặc 1 và ghi lý do vào cột ghi_chu.",
]


def make(src: Path, out: Path) -> None:
    df = pd.read_csv(src)
    df.insert(0, "stt", range(1, len(df) + 1))
    out.mkdir(parents=True, exist_ok=True)
    df[["stt", "user_id", "item_id", "rank"]].to_csv(out / "cham_giai_thich_khoa.csv", index=False)
    for who in ("A", "B"):
        wb = Workbook()
        ws = wb.active
        ws.title = "cham"
        cols = SHOW + CRITERIA + ["ghi_chu"]
        ws.append(cols)
        for r in df[SHOW].itertuples(index=False):
            ws.append(list(r) + [None, None, None])
        head = PatternFill("solid", fgColor="DDEBF7")
        for i, c in enumerate(cols, 1):
            cell = ws.cell(1, i)
            cell.font, cell.fill = Font(bold=True), head
            ws.column_dimensions[cell.column_letter].width = WIDTH[c]
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"1,0"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Chỉ nhập 1 hoặc 0", error="Chọn 1 (đúng) hoặc 0 (sai)")
        ws.add_data_validation(dv)
        for c in CRITERIA:
            letter = ws.cell(1, cols.index(c) + 1).column_letter
            dv.add(f"{letter}2:{letter}{len(df) + 1}")
        ws.freeze_panes = "C2"
        g = wb.create_sheet("huong_dan")
        for line in GUIDE:
            g.append([line])
        g.column_dimensions["A"].width = 140
        wb.save(out / f"cham_giai_thich_{who}.xlsx")
    print(f"Đã tạo {out}/cham_giai_thich_A.xlsx và _B.xlsx ({len(df)} gợi ý)")


def read(path: Path) -> pd.DataFrame:
    ws = load_workbook(path, read_only=True)["cham"]
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for c in CRITERIA:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("stt")


def score(d: Path) -> pd.DataFrame:
    a, b = read(d / "cham_giai_thich_A.xlsx"), read(d / "cham_giai_thich_B.xlsx")
    rows = []
    for c in CRITERIA:
        both = a[c].notna() & b[c].notna()
        rows.append({"tiêu chí": c, "đúng (A)": a[c].mean(), "đúng (B)": b[c].mean(),
                     "đúng (trung bình 2 người)": (a[c] + b[c]).mean() / 2,
                     "cả hai cùng chấm đúng": ((a[c] == 1) & (b[c] == 1))[both].mean(),
                     "đồng ý": (a[c] == b[c])[both].mean(),
                     "kappa": _kappa(list(a[c][both]), list(b[c][both])),
                     "số dòng đủ 2 người chấm": int(both.sum())})
    ok_a = (a[CRITERIA] == 1).all(axis=1)
    ok_b = (b[CRITERIA] == 1).all(axis=1)
    rows.append({"tiêu chí": "cả hai tiêu chí", "đúng (A)": ok_a.mean(), "đúng (B)": ok_b.mean(),
                 "đúng (trung bình 2 người)": (ok_a.mean() + ok_b.mean()) / 2,
                 "cả hai cùng chấm đúng": (ok_a & ok_b).mean(), "đồng ý": (ok_a == ok_b).mean(),
                 "kappa": _kappa(list(ok_a), list(ok_b)), "số dòng đủ 2 người chấm": len(a)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("src", type=Path)
    m.add_argument("out", type=Path)
    s = sub.add_parser("score")
    s.add_argument("dir", type=Path)
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.src, args.out)
    else:
        r = score(args.dir)
        print(r.round(3).to_string(index=False))
        r.to_csv(args.dir / "ket_qua_cham_giai_thich.csv", index=False)
        print("Mục tiêu mục 10.2: lời giải thích đúng ≥ 70% (dòng 'cả hai tiêu chí', trung bình 2 người)")


if __name__ == "__main__":
    main()
