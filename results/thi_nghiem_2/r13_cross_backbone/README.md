# R13: thí nghiệm chéo backbone, giai đoạn validation

Chạy ngày 15/12/2026 trên Kaggle (Tesla T4, 167 phút) bằng `notebooks/aspectrec_r13_cross_backbone.ipynb`. Gói dữ liệu 2026-12-12, luật v3. Thiết kế đăng ký trước ở `results/thi_nghiem_2/giao_thuc.md`, mục 10. Chỉ dùng validation; chưa đọc test 1 hay test 2.

## Kết luận ngắn

1. **Backbone LightCCF chọn được: τ = 0,36, α = 10** (NDCG@10 validation 0,0110, seed 0). Cấu hình này vẫn **nằm ở mép lưới mở rộng**. Theo giao thức, nhóm không mở rộng thêm và ghi đây là giới hạn. Các cấu hình đứng đầu (τ 0,32–0,36, α 5–10) chênh nhau tối đa 0,0001, nhỏ hơn nhiều so với độ dao động theo seed (0,0105–0,0110). Vì vậy lưới gần như đã phẳng ở vùng này.
2. **Trên validation, PPR giúp LightCCF ít hơn hẳn so với LightGCN.** So cấu hình B tốt nhất với A, trung bình 3 seed:
   - LightGCN: NDCG@10 tăng 4,1% (0,00848 → 0,00883), Recall@100 nhóm thưa tăng 52% (0,0047 → 0,0071).
   - LightCCF: NDCG@10 tăng 0,7% (0,01066 → 0,01073), Recall@100 nhóm thưa tăng 6% (0,0117 → 0,0124). β tốt nhất là 0,1, giá trị nhỏ nhất trong lưới.
   Kết quả này khớp dự đoán ghi trước.
3. **PPR vẫn là "núm vặn" độ phủ nhóm thưa trên LightCCF.** Khi tăng β, Recall@100 nhóm thưa của LightCCF tăng lên 0,0146 (β = 1) và 0,0149 (β = 4), sát mức PPR đứng riêng (0,0154). Trong khi đó NDCG@10 ở β = 1 (0,0090) vẫn cao hơn LightGCN đứng riêng (0,0085). Xem `duong_beta_hai_nhanh.csv`.
4. **Khía cạnh không giúp ở cả hai nhánh.** D chỉ hơn đối chứng Q(i) (D′) 0,5–0,7% NDCG@10. E không hơn B ở nhánh nào (LightGCN: 0,00869 so với 0,00883; LightCCF: 0,01071 so với 0,01073).
5. **LightCCF đứng riêng đã vượt mọi cấu hình gộp của nhánh LightGCN** trên validation: NDCG@10 0,0107 so với 0,0088 của B tốt nhất; Recall@100 nhóm thưa 0,0117 so với 0,0071.

Các bảng trên chọn tổ hợp tốt nhất mỗi cấu hình theo NDCG@10 trung bình 3 seed. Đây **chỉ là bảng mô tả**, chưa phải quy trình chọn của R02. Tham số gộp cho test 2 sẽ chọn bằng quy trình R02, áp như nhau cho cả hai nhánh. Mọi chênh lệch ở đây đều trên validation, nơi tham số được chọn, nên có thiên lệch lạc quan. Kiểm định thật sự làm trên test 2.

## Bảng tổng hợp (validation, trung bình 3 seed; `tong_hop_hai_nhanh_val.csv`)

| Backbone | Cấu hình | Tổ hợp | NDCG@10 | NDCG@10 dày | Recall@100 | Recall@100 thưa | Trúng top-10 thưa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGCN | A | A | 0,0085 | 0,0171 | 0,0486 | 0,0047 | 3,7 |
| LightGCN | B | β 0,3 | 0,0088 | 0,0175 | 0,0512 | 0,0071 | 7,0 |
| LightGCN | D | γ 0,1, k 3 | 0,0085 | 0,0172 | 0,0493 | 0,0045 | 3,3 |
| LightGCN | D′ (Q) | γ 0,1, k 3 | 0,0085 | 0,0171 | 0,0487 | 0,0043 | 3,3 |
| LightGCN | E | β 0,1, γ 0,1, λ 0,1, k 1 | 0,0087 | 0,0174 | 0,0495 | 0,0049 | 4,0 |
| LightCCF | A | A | 0,0107 | 0,0209 | 0,0600 | 0,0117 | 6,3 |
| LightCCF | B | β 0,1 | 0,0107 | 0,0209 | 0,0603 | 0,0124 | 7,3 |
| LightCCF | D | γ 0,3, k 1 | 0,0107 | 0,0209 | 0,0609 | 0,0110 | 5,7 |
| LightCCF | D′ (Q) | γ 0,1, k 1 | 0,0107 | 0,0209 | 0,0606 | 0,0117 | 5,7 |
| LightCCF | E | β 0,1, γ 0,1, λ 0,1, k 1 | 0,0107 | 0,0209 | 0,0608 | 0,0122 | 6,7 |

Cột NDCG@10 làm tròn 4 chữ số; số 5 chữ số nằm trong file CSV.

## LightCCF đã chọn theo seed (`lightccf_val_seeds.csv`)

| Seed | Epoch tốt nhất | NDCG@10 | Recall@100 thưa |
| --- | --- | --- | --- |
| 0 | 45 | 0,0110 | 0,0114 |
| 1 | 60 | 0,0105 | 0,0118 |
| 2 | 45 | 0,0105 | 0,0121 |

Seed 0 lặp lại đúng số của lưới (lệch 0). Khi chấm test 2, LightCCF học lại 45 epoch (epoch tốt nhất của seed 0), theo giao thức.

## Các file

| File | Nội dung |
| --- | --- |
| `REPORT_R13.md` | báo cáo notebook tự sinh |
| `lightccf_val_luoi_mo_rong.csv` | 18 cấu hình LightCCF (9 của R12 + 9 mới), seed 0 |
| `lightccf_chon.json` | cấu hình chọn, cờ mép lưới, epoch và chỉ số theo seed |
| `lightccf_val_seeds.csv` | cấu hình chọn với seed 0, 1, 2 |
| `fusion_val_lccf_seed{0,1,2}.csv` | lưới gộp điểm nhánh LightCCF (193 tổ hợp mỗi seed) |
| `per_user_val_lccf_seed{0,1,2}.csv.gz` | chỉ số theo người dùng của A, B và PPR |
| `duong_beta_val_lccf.csv`, `duong_beta_hai_nhanh.csv` | đường β (λ = 0) của nhánh LightCCF và so với nhánh LightGCN |
| `tong_hop_hai_nhanh_val.csv` | bảng mô tả ở trên; nhánh LightGCN lấy từ `results/thi_nghiem_2/tn2_val/fusion_val_seed*.csv` |
| `lccf_val_*_run.json`, `*_history.csv` | cấu hình và lịch sử học của từng lần chạy |
| `manifest_goi_du_lieu.json` | manifest của gói dữ liệu đã dùng |

Embedding không lưu trong repo (khoảng 30 MB mỗi lần chạy); bản gốc nằm trong output của phiên Kaggle.
