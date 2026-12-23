# R05: luật v3 trên tập gold mới G2

Chấm một lần ngày 23/12/2026, luật `v3` (đã đóng băng, không sửa sau khi chấm). R04 (luật v4) và R11 (LLM) đã dừng ngày 21/12/2026, nên đây chỉ là phép kiểm tra luật v3 trên dữ liệu mới, không phải phép so v3 với v4 như kế hoạch ban đầu.

## Tập G2

- 60 review mới, 12 review mỗi mức sao, toàn bộ là tập đánh giá; không trùng review nào với tập gold đợt 1 (`scripts/08_make_gold.py ... --exclude gold/gold_reviews.csv`).
- `gold/g2/nhan_A.xlsx`: một thành viên trong nhóm gán cả 60 review. Đây là nhãn dùng để chấm, không qua bước thống nhất.
- `gold/g2/nhan_B.xlsx`: 30 review gán chung, **do Claude (trợ lý AI) gán**, không phải người. Claude gán theo `gold/HUONG_DAN_GAN_NHAN.md`, không mở `nhan_A.xlsx`, `gold_reviews.csv` (có số sao) hay kết quả của máy trước khi gán xong. Kappa vì vậy là độ đồng ý giữa người và Claude.

## Kết quả

| Chỉ số | G2 (60 review) | Test đợt 1 (70 review) |
| --- | --- | --- |
| F1 phát hiện khía cạnh | 0,61 [0,54; 0,68] | 0,65 [0,57; 0,72] |
| P / R phát hiện | 0,59 / 0,64 | 0,61 / 0,70 |
| F1 bộ (khía cạnh, cảm xúc) | 0,35 [0,27; 0,43] | 0,39 [0,32; 0,46] |
| Macro-F1 cảm xúc | 0,44 | 0,45 |
| Kappa phát hiện / nhãn đầy đủ | 0,76 / 0,74 (người và Claude, 30 review) | 0,85 / 0,84 (hai người, 35 review) |

Hiệu F1 phát hiện G2 trừ đợt 1: −0,04 [−0,13; 0,07]. Khoảng tin cậy 95% lấy từ bootstrap 1.000 lần theo review, seed 2026.

Lỗi: 135 lỗi, gồm 56 thừa, 45 bỏ sót và 34 sai cảm xúc. Màn hình (1 đúng trên 16 lần gán) và Camera (6 lần gán, gold không có lần nào) gây 21 lỗi thừa. Cột `nhom_loi` trong `gold/g2/loi_test.csv` chưa được phân loại tay.

## File

| File | Nội dung | Cách tạo |
| --- | --- | --- |
| `ket_qua_v3_g2.json` | P/R/F1, theo khía cạnh, kappa | `python scripts/09_eval_gold.py gold/g2 --split test` (bản gốc ở `gold/g2/ket_qua_test.json`) |
| `bootstrap_f1.json` | Khoảng tin cậy của F1 trên G2 và test đợt 1 | `python scripts/20_bootstrap_gold_f1.py gold/g2 gold results/thi_nghiem_2/r05_gold_g2/bootstrap_f1.json` |
| `gold/g2/loi_test.csv` | Danh sách 135 lỗi | do `09_eval_gold.py` ghi |
