# Thư mục artifact cho demo

Demo chỉ đọc kết quả tính sẵn theo hợp đồng trong `aspectrec/schema.py`. Không có `artifacts/demo/` thì demo tự dùng dữ liệu giả.

- `artifacts/demo/`: kết quả **thật**, đã thu gọn (khoảng 200–500 người dùng demo, dưới ~20 MB), được commit để Streamlit Cloud và Docker dùng.
- Thư mục khác trong `artifacts/` bị `.gitignore` bỏ qua: dùng cho kết quả chạy thử.

Trước khi commit, kiểm tra:

```bash
python -m aspectrec.schema artifacts/demo
```

CI cũng chạy lại kiểm tra này (test `test_committed_demo_artifacts_are_valid`).
