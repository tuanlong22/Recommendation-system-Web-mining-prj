<!-- Tiêu đề PR theo mẫu: <loại>(<phạm vi>): <mô tả> [<mã việc>]. Xem CONTRIBUTING.md -->

## Việc

Mã việc trong bảng giao việc: T__

## Thay đổi

<!-- Liệt kê ngắn những gì đã sửa và vì sao. -->

-

## Cách kiểm tra

<!-- Lệnh đã chạy, ảnh chụp nếu đổi giao diện demo, hoặc file đã mở để xem. -->

-

## Ảnh hưởng tới số liệu trong báo cáo

- [ ] Không đổi con số nào trong báo cáo hoặc đề xuất
- [ ] Có đổi: kết quả mới nằm ở `results/...` và đã cập nhật các mục: ...

## Kiểm tra trước khi merge

- [ ] `ruff check .` sạch và `pytest` qua (bỏ qua nếu PR chỉ sửa tài liệu)
- [ ] Không chỉnh luật Opinion Mining hay tham số gộp điểm dựa trên tập test
- [ ] Không sửa notebook bằng tay (sửa `scripts/make_notebook.py`)
- [ ] Không commit `data/`, `build/` hoặc file lớn hơn 50 MB
- [ ] Đã cập nhật README hoặc tài liệu nếu đổi cách chạy
