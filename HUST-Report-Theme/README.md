# HUST Report Theme

Theme LaTeX cho báo cáo học thuật khổ A4, dùng bảng màu đỏ HUST và các logo
đã có trong `../HUST-Beamer-Theme/assets/` (không sao chép lại ảnh).

## Thành phần

- `hustreport.sty`: bố cục A4, lề báo cáo, font chữ, tiêu đề chương/mục,
  header/footer, màu liên kết và trang bìa. Tùy chọn `[vietnamese]` là mặc
  định; dùng `[english]` cho nhãn bìa, tiêu đề và placeholder tiếng Anh.
- `AspectRec_report_vi.tex`, `AspectRec_report_en.tex`: nội dung báo cáo tiếng
  Việt và tiếng Anh; PDF cùng tên là bản đã biên dịch.
- `aspectrec-report.sty`: macro dùng chung. `\LANG{...}{...}` chọn ngôn ngữ,
  `\V{0.65}` in số với dấu thập phân đúng theo ngôn ngữ.
- `floats/`: hình và bảng dùng chung cho hai bản, nên sửa một lần là đủ.
- `generated/`: số liệu của bảng và hình, sinh từ `results/` bằng
  `python scripts/21_report_assets.py` (chạy ở gốc repo). Không sửa tay.
- `references.bib`: tài liệu tham khảo.

## Biên dịch

Cần LuaLaTeX và các gói LaTeX được nạp trong `hustreport.sty`. Chạy từ thư mục
này để các đường dẫn logo tương đối được phân giải đúng:

```bash
latexmk -lualatex AspectRec_report_vi.tex
latexmk -lualatex AspectRec_report_en.tex
```

Mỗi lệnh tạo PDF cùng tên trong thư mục hiện tại. Có thể dùng
`-outdir=<thư_mục>` để chọn nơi lưu đầu ra. Nếu chạy từ repo gốc, dùng `-cd`
để LaTeX làm việc từ thư mục chứa file:

```bash
latexmk -cd -lualatex HUST-Report-Theme/AspectRec_report_vi.tex
```

Sau khi chỉnh sửa mẫu, chạy lại lệnh tương ứng để cập nhật PDF xem trước đã
được lưu trong repo.

## Tùy chỉnh

Sửa thông tin bìa trong phần đầu file ngôn ngữ tương ứng (`\title`,
`\reportsubtitle`, `\reportcourse`, `\reportadvisor`, `\reportgroup`,
`\reportmembers`, `\reportlocation`, `\date`). Thành viên được liệt kê theo
dòng tên và mã số sinh viên. Thay các placeholder trong ngoặc vuông bằng nội
dung đã được kiểm chứng; mọi số liệu trong báo cáo cần truy được về một file
trong `results/`.

Logo trên bìa đã được thu nhỏ để làm yếu tố nhận diện phụ. Các file logo được
tham chiếu trực tiếp từ `HUST-Beamer-Theme/assets/`, nên giữ hai thư mục theme
cạnh nhau trong repo.
