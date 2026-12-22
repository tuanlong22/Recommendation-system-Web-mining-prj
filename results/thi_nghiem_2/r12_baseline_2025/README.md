# R12: baseline năm 2025 (LightCCF, CAGED)

Chạy ngày 15/12/2026 trên Kaggle (Tesla T4, 91 phút) bằng `notebooks/aspectrec_r12_baseline_2025.ipynb`, gói dữ liệu 2026-12-12T16:56:04, luật v3. LightGCN seed 0 chạy lại khớp thí nghiệm 2 (lệch 8,3 × 10⁻¹⁷). Lưới và quy tắc chọn ghi trước trong `results/thi_nghiem_2/giao_thuc.md`, mục 9.

## Kết luận

- **LightCCF mạnh hơn LightGCN và mọi cấu hình đã có của hệ thống**, ở cả độ chính xác chung lẫn nhóm thưa. Trên validation, NDCG@10 tăng từ 0,0083 lên 0,0106 (+28%) và Recall@100 nhóm thưa từ 0,0041 lên 0,0128 (gấp 3,1 lần). Cả 9 cấu hình LightCCF đều hơn LightGCN.
- **CAGED không giúp.** Với ε = 0,001 (cấu hình được chọn), kết quả gần như trùng LightGCN; ε lớn hơn làm kém đi (ε = 0,1: NDCG@10 0,0079). β không ảnh hưởng.
- **Cấu hình LightCCF được chọn nằm ở mép lưới:** τ = 0,28 và α = 5 đều là giá trị lớn nhất của lưới. Có thể còn cấu hình tốt hơn ngoài lưới.
- Thứ hạng trung vị của sản phẩm thưa đúng của LightCCF lại kém hơn LightGCN (11.002 so với 9.716 trên validation), dù Recall@100 nhóm thưa cao hơn nhiều: LightCCF đưa được nhiều sản phẩm thưa vào top-100 hơn nhưng đẩy phần còn lại xuống sâu hơn.

## Validation (cấu hình chọn, `chon_val.csv`)

| Mô hình | Tham số | Epoch | NDCG@10 | Recall@20 | NDCG@10 dày | Recall@100 thưa | Trúng top-10 thưa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGCN | 3 lớp | 50 | 0,0083 | 0,0179 | 0,0168 | 0,0041 | 2 |
| LightCCF | τ = 0,28; α = 5 | 45 | 0,0106 | 0,0247 | 0,0206 | 0,0128 | 7 |
| CAGED | ε = 0,001; β = 0; cập nhật ở epoch 5, 10, 15, 25 | 50 | 0,0084 | 0,0182 | 0,0168 | 0,0041 | 2 |

Toàn bộ lưới: `lightccf_val.csv`, `caged_val.csv`.

## Test 1 (`test1_r12.csv`)

Test 1 đã được dùng ở đợt 1. Bảng này chỉ để so với Bảng 2 và không dùng để chọn gì. Chưa có bootstrap.

| Mô hình | NDCG@10 | Recall@100 | NDCG@10 dày | Recall@100 thưa | Trúng top-10 thưa |
| --- | --- | --- | --- | --- | --- |
| A: LightGCN (Bảng 2) | 0,0086 | 0,0535 | 0,0170 | 0,0017 | 1 |
| B: + PPR (Bảng 2) | 0,0090 | 0,0547 | 0,0178 | 0,0025 | 3 |
| E: đề xuất (Bảng 2) | 0,0089 | 0,0547 | 0,0176 | 0,0022 | 1 |
| LightCCF | 0,0105 | 0,0576 | 0,0203 | 0,0117 | 4 |
| CAGED | 0,0087 | 0,0538 | 0,0171 | 0,0017 | 1 |

Số của A, B, E lấy từ `results/kaggle_2026-12-12/bang2_test.csv`.

## File

- `REPORT_R12.md`: báo cáo notebook in ra.
- `tham_so_r12.json`: cấu hình chọn, epoch và lịch cập nhật của CAGED (dùng cho `tham_so_chot.json` của R10).
- `lightccf_val.csv`, `caged_val.csv`, `chon_val.csv`, `test1_r12.csv`: các bảng.
- `*_run.json`, `*_history.csv`: cấu hình và đường học của từng lần chạy.
- `lightccf_test1_*`, `caged_test1_*`: chỉ số theo nhóm và theo người dùng trên test 1 (dùng được cho bootstrap).
- `manifest_goi_du_lieu.json`: thông tin gói dữ liệu Kaggle.
