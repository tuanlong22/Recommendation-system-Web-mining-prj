---
name: kiem-tra-truoc-pr
description: Kiểm tra một thay đổi trong repo AspectRec trước khi commit hoặc mở pull request; dùng khi người dùng nói sắp tạo PR, nhờ kiểm tra trước khi push, hoặc hỏi thay đổi đã sẵn sàng chưa.
---

# Kiểm tra trước khi mở pull request

Làm lần lượt các bước sau và báo kết quả từng bước. Bước nào hỏng thì dừng, chỉ ra nguyên nhân, đừng tự sửa nếu người dùng chưa đồng ý.

1. **Nhánh và phạm vi.** Chạy `git status` và `git diff --stat main...HEAD`.
   - Tên nhánh phải theo mẫu `<loại>/<mã việc>-<mô tả>` trong `CONTRIBUTING.md`.
   - Nếu thay đổi gồm nhiều việc không liên quan (ví dụ vừa sửa demo vừa sửa báo cáo), đề nghị tách thành nhiều PR.
   - Không có file trong `data/`, `build/`, và không có file nào lớn hơn 50 MB.

2. **Lint và test.** Bỏ qua bước này nếu thay đổi chỉ gồm file `.md` hoặc ảnh.
   - Chạy `ruff check .`.
   - Chạy `pytest -q`. Trên máy có Windows Application Control, chạy `python -X utf8 tools/run_pytest.py -p no:cacheprovider` thay thế.
   - Nếu thay đổi chạm `demo/` hoặc `artifacts/`, chạy thêm `python -m aspectrec.schema artifacts/demo`.

3. **Quy tắc trung thực của kết quả** (mục "Quy tắc giữ kết quả trung thực" trong `CONTRIBUTING.md`):
   - Nếu `aspectrec/aspects.py` hoặc `aspectrec/opinion.py` đổi, `LEXICON_VERSION` phải tăng và có test mới.
   - Nếu `notebooks/*.ipynb` đổi, `scripts/make_notebook.py` cũng phải đổi theo và notebook phải được sinh lại bằng script.
   - Nếu file trong `bao_cao/` hoặc `docs/` có con số mới, tìm con số đó trong `results/`. Không tìm thấy thì báo cho người dùng.

4. **Soạn tiêu đề và mô tả PR.**
   - Tiêu đề theo mẫu `<loại>(<phạm vi>): <mô tả> [<mã việc>]`.
   - Mô tả điền theo `.github/pull_request_template.md`, dựa trên diff thật; mục nào chưa kiểm tra thì nói rõ là chưa kiểm tra.
   - Đưa bản soạn cho người dùng xem. Không tự push, không tự mở PR nếu người dùng chưa yêu cầu.
