# Quy trình làm việc trên GitHub

Tài liệu này áp dụng cho cả nhóm. Mục tiêu là `main` luôn chạy được: test xanh, demo mở được và số liệu trong báo cáo khớp với `results/`.

## Tóm tắt một vòng làm việc

1. Nhận việc trong bảng giao việc (gửi trong nhóm chat). Mỗi việc có một mã, ví dụ `T05`.
2. Cập nhật `main` rồi tạo nhánh mới từ đó: `git switch main && git pull && git switch -c docs/T05-ra-soat-motivation`.
3. Làm việc và commit theo quy ước ở dưới.
4. Trước khi mở pull request, chạy kiểm tra ở mục "Trước khi mở pull request".
5. Push nhánh lên, mở pull request vào `main` và điền đủ mẫu.
6. Người review ghi trong bảng giao việc duyệt. CI xanh và có một người duyệt thì người mở PR bấm **Squash and merge**, rồi xóa nhánh.
7. Đổi trạng thái việc trong bảng giao việc thành "Xong" và dán link PR vào cột "Nhánh / PR".

Không push thẳng lên `main`. Nhánh `demo-live` do CD tự cập nhật, không ai sửa tay.

## Đặt tên nhánh

Mẫu: `<loại>/<mã việc>-<mô tả ngắn>`. Viết chữ thường, không dấu, nối bằng gạch ngang.

| Loại | Dùng khi | Ví dụ |
| --- | --- | --- |
| `feat` | Thêm chức năng cho code hoặc demo | `feat/T22-ten-san-pham-demo` |
| `fix` | Sửa lỗi | `fix/T21-dinh-dang-ngay-sidebar` |
| `docs` | Báo cáo, đề xuất, README, tài liệu | `docs/T05-ra-soat-motivation` |
| `exp` | Thí nghiệm hoặc chạy lại trên Kaggle, kèm kết quả trong `results/` | `exp/T25-them-seed-lightgcn` |
| `data` | Nhãn gold, file chấm, tài nguyên trong `resources/` | `data/T23-ghi-chu-cham-b` |
| `refactor`, `test`, `ci`, `chore` | Sắp xếp lại code, thêm test, sửa CI, việc lặt vặt | `ci/T01-bao-ve-nhanh-main` |

Việc không có trong bảng giao việc thì dùng `misc` thay cho mã việc, ví dụ `fix/misc-loi-chinh-ta-readme`. Nếu việc đó lớn hơn vài dòng, thêm nó vào bảng trước.

## Commit

Mẫu: `<loại>(<phạm vi>): <mô tả bằng tiếng Việt> [<mã việc>]`

- **Loại:** giống loại nhánh.
- **Phạm vi:** phần bị sửa, một trong `opinion`, `profiles`, `graph`, `cf`, `pipeline`, `demo`, `bao-cao`, `de-xuat`, `gold`, `notebook`, `ci`, `repo`.
- **Mô tả:** dưới 72 ký tự, nói việc đã làm, bắt đầu bằng động từ.

Ví dụ:

```
docs(bao-cao): rà soát số liệu phần Đánh giá theo results/ [T06]
fix(demo): rút gọn thời điểm chia dữ liệu ở thanh bên [T21]
exp(notebook): chạy LightGCN thêm seed 1 và 2 trên Kaggle [T25]
```

Nếu cần giải thích thêm, để trống một dòng sau tiêu đề rồi viết phần thân. Mỗi commit nên làm một việc; đừng gộp sửa code và sửa báo cáo vào cùng một commit.

## Pull request

- **Tiêu đề** theo đúng mẫu commit, ví dụ `docs(bao-cao): rà soát phần Motivation [T05]`. Khi squash merge, GitHub dùng tiêu đề này làm commit trên `main`.
- **Mô tả** theo mẫu có sẵn (`.github/pull_request_template.md`): làm việc gì, thay đổi gì, kiểm tra thế nào, có làm đổi số liệu trong báo cáo không.
- **Một PR, một việc.** PR quá 400 dòng thay đổi (không tính file kết quả hoặc ảnh) thì nên tách ra.
- **Người review** là người ghi trong cột "Review" của bảng giao việc. Nếu PR chạm vào `aspectrec/` hoặc `notebooks/`, thêm Long vào danh sách review.
- **Góp ý review** viết rõ đó là lỗi phải sửa hay chỉ là gợi ý. Người mở PR trả lời từng góp ý trước khi merge.

## Trước khi mở pull request

```bash
ruff check .
pytest -q
python -m aspectrec.schema artifacts/demo     # nếu có sửa demo hoặc artifacts/
```

Trên máy có Windows Application Control, dùng `python -X utf8 tools/run_pytest.py -p no:cacheprovider` thay cho `pytest` (xem README). CI chạy lại toàn bộ các bước này trên Ubuntu và Windows.

PR chỉ sửa tài liệu thì không cần chạy test, nhưng phải mở file Markdown ra xem hình và bảng có hiện đúng không.

## Quy tắc giữ kết quả trung thực

Các quy tắc này bảo vệ con số trong báo cáo, nên người review phải kiểm tra:

1. **Không chỉnh luật Opinion Mining sau khi đã xem tập test gold.** Tập test 70 review đã chấm một lần với luật v3. Nếu sửa `aspectrec/aspects.py` hoặc `opinion.py`, phải tăng `LEXICON_VERSION`, và kết quả mới chỉ được ghi là "sau khi xem test".
2. **Không chọn lại tham số gộp điểm bằng tập test.** Tham số chọn trên validation. Mọi phân tích khác trên test phải ghi rõ là phân tích bổ sung, như mục 5.5 của báo cáo.
3. **Mọi con số trong báo cáo phải lấy từ một file trong `results/`.** Chạy lại thí nghiệm thì lưu vào thư mục mới `results/<nguồn>_<ngày>/`, không ghi đè thư mục cũ.
4. **Không sửa notebook bằng tay.** Sửa `scripts/make_notebook.py` rồi chạy `python scripts/make_notebook.py` để sinh lại.
5. **Không commit dữ liệu gốc.** `data/` và `build/` đã nằm trong `.gitignore`. File lớn hơn 50 MB thì hỏi Long trước.

## File khó gộp

File nhị phân như `.xlsx`, `.docx`, `.pptx` và ảnh không gộp được khi hai người cùng sửa.

- **Báo cáo cuối và slide:** mỗi file có một người giữ (cột "Phụ trách" của T13 và T15). Người khác góp ý bằng comment, không sửa thẳng.
- **File nhãn trong `gold/`:** mỗi file chỉ một người chấm sửa.

## Thiết lập trên GitHub (Long làm một lần)

- **Settings → Actions → General → Workflow permissions:** chọn *Read and write*. CD cần quyền này để đẩy ảnh Docker và cập nhật `demo-live`.
- **Settings → Branches → Add rule cho `main`:** bật *Require a pull request before merging* (1 approval), *Require status checks to pass* (chọn `lint`, `test (ubuntu-latest)`, `test (windows-latest)` và `docker`; các mục này chỉ hiện ra sau lần chạy CI đầu tiên), và *Require linear history*.
- **Settings → General → Pull Requests:** chỉ bật *Allow squash merging*, và bật *Automatically delete head branches*.
