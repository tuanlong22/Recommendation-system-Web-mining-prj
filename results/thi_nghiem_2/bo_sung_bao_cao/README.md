# Thống kê và phân tích bổ sung cho báo cáo cuối

Sinh bằng `python scripts/21_report_assets.py` từ chỉ số theo người dùng đã lưu; không chạy lại mô hình nào.

- `eda_nguoi_dung.csv`: lượt mua mỗi người dùng được chấm và trần Recall (tỷ lệ đáp án có trong dữ liệu học, trung bình
  theo người dùng) trên validation, test 1, test 2.
- `eda_phan_bo_luot_mua.csv`: phân bố số lượt mua mỗi người dùng (%).
- `bootstrap_bo_sung.csv`: **phân tích bổ sung**, làm sau khi đã xem test 1 và test 2, không nằm trong các cặp đăng ký
  trước. Bootstrap 1.000 lần theo người dùng, seed 0, cùng hàm với các lần chạy chính (script kiểm tra lặp lại đúng số
  của B-new − A trước khi tính). Không dùng để chọn tham số.
