# AspectRec: hướng dẫn cho Claude Code

BTL Web Mining. Hệ thống gợi ý cho sản phẩm ít tương tác (Amazon Reviews 2023, danh mục Cell Phones & Accessories). Hệ thống gộp ba thành phần: LightGCN, Personalized PageRank trên đồ thị người dùng–sản phẩm–khía cạnh, và Opinion Mining dựa trên từ điển (Hu & Liu 2004). Đề xuất đầy đủ nằm ở `docs/DE_XUAT_BTL_AspectRec.md`; bản nháp báo cáo nằm ở `bao_cao/`.

## Ngôn ngữ

- Trả lời và viết tài liệu bằng tiếng Việt tự nhiên: tự xưng "mình", gọi người dùng là "bạn", câu đầu nêu kết luận.
- Văn bản dùng dấu phẩy thập phân (0,65); code và cấu hình dùng dấu chấm.
- Thuật ngữ đã thống nhất: nhóm thưa / nhóm dày, khía cạnh, hồ sơ khía cạnh, gộp điểm, lời giải thích. Tên mô hình giữ nguyên tiếng Anh.

## Lệnh

```bash
ruff check .                                   # lint
pytest -q                                      # test
python -m aspectrec.schema artifacts/demo      # kiểm tra dữ liệu demo, gồm cả kiểm tra rò rỉ
streamlit run demo/app.py                      # demo
python scripts/make_notebook.py                # sinh lại hai notebook
python scripts/14_figures.py results/kaggle_2026-12-12   # vẽ lại Hình 1–3
```

Trên máy có Windows Application Control (pandas trong venv mới bị chặn), dùng `python -X utf8 tools/run_pytest.py -p no:cacheprovider` và `python -X utf8 tools/run_streamlit.py`. Torch và scipy không chạy được trên máy đó: phần huấn luyện chạy trên Kaggle bằng `notebooks/aspectrec_pipeline.ipynb`.

## Quy tắc không được phá

1. **`aspectrec/aspects.py` là nguồn duy nhất của taxonomy và luật.** Sửa luật thì phải tăng `LEXICON_VERSION` và thêm test vào `tests/test_opinion.py`.
2. **Tập test không được dùng để tinh chỉnh.** Không sửa luật Opinion Mining theo lỗi trên tập test gold, và không chọn lại β, γ, λ, k bằng kết quả test. Mọi phân tích làm sau khi đã xem test phải ghi rõ là "phân tích bổ sung".
3. **Số liệu trong báo cáo phải truy được về một file trong `results/`.** Không gõ tay con số mới. Chạy lại thí nghiệm thì lưu vào thư mục mới, không ghi đè.
4. **Notebook được sinh từ `scripts/make_notebook.py`.** Không sửa file `.ipynb` trực tiếp.
5. **Không commit `data/`, `build/`** hoặc file lớn hơn 50 MB.
6. **Không dùng tiêu chí "Q(i) không cá nhân hóa" như một phần của hệ thống đề xuất.** Nó chỉ là đối chứng D′.

## Quy trình git

Đọc `CONTRIBUTING.md`. Tóm tắt: nhánh `<loại>/<mã việc>-<mô tả>`, commit `<loại>(<phạm vi>): <mô tả> [<mã việc>]`, mở pull request vào `main` theo mẫu, squash merge sau khi CI xanh và có một người duyệt. Mã việc lấy từ bảng giao việc (gửi trong nhóm chat); bảng này không nằm trong repo.

Trước khi đề nghị mở pull request, chạy skill `kiem-tra-truoc-pr`.
