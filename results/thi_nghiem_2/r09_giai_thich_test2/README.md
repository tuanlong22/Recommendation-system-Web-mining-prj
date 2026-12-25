# R09: chấm 60 lời giải thích của E-new trên test 2

Chấm ngày 23/12/2026 (file B) và 25/12/2026 (file A), theo `gold/giai_thich/HUONG_DAN_CHAM.md`.

## Ai chấm

- **File B:** Dương.
- **File A:** Claude (trợ lý AI), chấm thay Linh vì sát hạn nộp. Kế hoạch ban đầu là hai người chấm, nên đây là một **sai lệch so với kế hoạch**. Kappa ở đây đo độ đồng ý giữa một người và một trợ lý AI, không so trực tiếp được với kappa giữa hai người ở đợt 1.
- Nhãn A được commit trước khi nhãn B được mở. Không nhãn nào bị sửa sau khi so hai file.

## Kết quả

| Tiêu chí | A (Claude) | B (Dương) | Trung bình | Đồng ý | Kappa |
| --- | --- | --- | --- | --- | --- |
| Câu bằng chứng khen đúng khía cạnh | 71,7% | 71,7% | 71,7% | 96,7% | 0,92 |
| Đúng khía cạnh người dùng quan tâm | 78,3% | 85,0% | 81,7% | 93,3% | 0,78 |
| **Đúng cả hai tiêu chí** | **58,3%** | **61,7%** | **60,0%** | 96,7% | 0,93 |

Sai số của 60,0% là khoảng ±12 điểm phần trăm (1,96 · √(p(1 − p)/60)), coi 60 dòng là độc lập. Thực tế 60 dòng chỉ có 31 sản phẩm và một số câu bằng chứng lặp lại, nên sai số thật có thể lớn hơn.

## File

- `ket_qua_cham_giai_thich.csv`: sinh bằng `python scripts/13_explanations.py score gold/giai_thich/test2`.
- `theo_khia_canh.csv`: tỷ lệ đúng theo khía cạnh, trung bình của hai bản chấm.
