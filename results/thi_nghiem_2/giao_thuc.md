# Giao thức thí nghiệm 2

File này ghi **mọi lựa chọn trước khi chạy test 2** (tháng 4/2023). Quy tắc chung nằm ở `docs/KE_HOACH_THI_NGHIEM_2.md`, mục 2. Mỗi mục được điền và commit **trước** khi người phụ trách xem kết quả mà mục đó dùng để quyết định. Mọi ô đã được điền và giao thức **đóng băng ngày 22/12/2026**, trước khi chạy test 2.

Sau khi R10 điền xong mục 8 và commit, file này không được sửa nữa. Mọi phân tích làm thêm sau khi đã thấy test 2 phải ghi là phân tích bổ sung.

## 1. Dữ liệu

| Mục | Giá trị |
| --- | --- |
| Chọn tham số trên | validation 21/1–27/2/2023 (giống đợt 1) |
| Dữ liệu học khi chấm test 2 | train + val + test, đến 31/3/2023 |
| Test 2 | 1/4–30/4/2023, tạo bằng `scripts/15_make_test2.py` |
| Số người dùng được chấm | 3.206 |
| Lượt mua mới được chấm | 7.420: thưa 1.695, dày 3.578, sản phẩm mới 2.147 (không chấm được) |
| Người dùng có ít nhất một lượt mua vào sản phẩm thưa | 1.231 |
| Thống kê đầy đủ | `results/thi_nghiem_2/stats_test2.json` |

## 2. Chọn β (R02)

Ghi α và công thức **trước** khi tính trên validation.

| Mục | Giá trị |
| --- | --- |
| α | 0.5 (chốt trong `docs/KE_HOACH_THI_NGHIEM_2.md`, mục R02, trước khi có lưới β mở rộng) |
| Mục tiêu kết hợp | J(β) = α · NDCG@10_dày / NDCG@10_dày(A) + (1 − α) · Recall@100_thưa / Recall@100_thưa(A) |
| Lưới β | 0.1, 0.3, 0.5, 1, 2, 4 |
| Quy tắc khi hòa | chọn β nhỏ hơn |
| Chiến lược được chọn | (a) NDCG@10 toàn bộ trên validation, trung bình 3 seed (`results/thi_nghiem_2/r02_chon_beta/`, `so_sanh_chien_luoc.csv`) |
| β cho B-new (và λ) | β = 0.3, λ = 0 |
| β, γ, λ, k cho E-new | β = 0.1, γ = 0.1, λ = 0.1, k = 1 |
| Commit ghi α | commit đầu tiên chứa file này |

## 3. β thích ứng theo người dùng (R07)

| Mục | Giá trị |
| --- | --- |
| Cách chia người dùng | 3 nhóm theo số tương tác trong dữ liệu học của giai đoạn đang chấm: **≤ 3, 4–5, ≥ 6** |
| Vì sao đổi ranh giới (13/12/2026, trước khi xem chỉ số theo nhóm) | Ranh giới phân vị 33/67 đăng ký trước bị suy biến: số tương tác dồn ở 5 nên hai phân vị là 5 và 6, nhóm giữa chỉ có 994 người dùng được chấm. Ranh giới mới chia người dùng được chấm trên validation thành 3.478 / 4.075 / 4.483 người. |
| Ứng viên | β ∈ {0 (tức A); 0.1; 0.3; 0.5; 1; 2; 4}, λ = 0 |
| Cách chọn β cho từng nhóm | dùng **đúng chiến lược R02 chốt** (a, b hoặc c), tính trên người dùng của nhóm, lấy trung bình chỉ số qua 3 seed rồi mới so |
| Điều kiện dùng B-adapt trên test 2 | chia đôi ngẫu nhiên người dùng validation 20 lần (chọn trên một nửa, chấm trên nửa kia); B-adapt phải hơn B-new (một β cho mọi người, cùng chiến lược) về tiêu chí của chiến lược đó, trung bình dương và dương ở ít nhất 15/20 lần chia |
| Chuẩn hóa J trong R07 | bằng giá trị của A trên toàn bộ validation, một hằng số chung cho mọi nhóm và mọi lần chia (sửa ngày 13/12/2026 sau khi script báo lỗi chia cho 0 ở một nửa dữ liệu, trước khi in kết quả nào) |
| Script | `scripts/16_beta_theo_nhom.py`, kết quả ở `results/thi_nghiem_2/r07_beta_theo_nhom/` |
| β cho từng nhóm (≤ 3 / 4–5 / ≥ 6) | chiến lược a: 0 / 0.1 / 0.3; chiến lược b: 4 / 4 / 4; chiến lược c: 4 / 4 / 4 (`results/thi_nghiem_2/r07_beta_theo_nhom/tom_tat.json`) |
| Có dùng B-adapt trên test 2 không | chỉ khi R02 chốt chiến lược a (đạt 15/20 lần chia, vừa đủ ngưỡng); với b hoặc c thì không, vì B-adapt trùng B-new |

## 4. Luật Opinion Mining (R04)

| Mục | Giá trị |
| --- | --- |
| Quy tắc chọn | dùng v4 nếu F1 phát hiện khía cạnh trên G2 của v4 không thấp hơn v3 |
| F1 trên G2: v3 / v4 | không chấm trong R04: R04 dừng ngày 21/12/2026 vì thiếu thời gian, không có luật v4 |
| Phiên bản dùng cho test 2 | **v3** (luật đã dùng ở đợt 1, không đổi) |

## 5. Hồ sơ khía cạnh (R06)

| Mục | Giá trị |
| --- | --- |
| Biến thể đưa vào chấm trên validation | không có: R06 dừng ngày 21/12/2026 vì thiếu thời gian |
| Biến thể được chọn (theo quy tắc chọn của mục 2) | hồ sơ gốc (`profile_variant` = `goc`), như đợt 1 |

## 6. So sánh mô hình Opinion Mining (R11)

| Mục | Giá trị |
| --- | --- |
| Commit của file prompt (trước khi chạy test cũ và G2) | không có: R11 dừng ngày 21/12/2026 vì thiếu thời gian |
| Có thử bản lai trong E-new không | không; E-new dùng cảm xúc của từ điển v3 |

## 7. Lời giải thích (R08)

| Mục | Giá trị |
| --- | --- |
| Phiên bản bộ lọc (commit) | không dùng bộ lọc: R08 dừng ngày 21/12/2026 vì thiếu thời gian; lời giải thích sinh bằng `aspectrec/explain.py` như đợt 1 |

## 8. Chạy test 2 (R10)

> **Ghi nhận sự cố (13/12/2026).** Khi giả lập notebook test 2 trên máy để kiểm tra code (LightGCN dùng embedding ngẫu nhiên), bộ giả lập đọc nhầm tập test 2 thật. Người chạy giả lập đã thấy chỉ số của Popularity trên test 2 và mức trùng top-20 giữa PPR và Popularity trên 100 người dùng; dòng độ chính xác của PPR có trong đầu ra nhưng không được đọc. Không tham số nào được chọn từ các số này: Popularity không có tham số, λ của PPR đã cố định. Đầu ra giả lập đã bị xóa, không có số nào được ghi vào `results/`. Từ nay bộ giả lập thay test 2 bằng dữ liệu giả.


| Mục | Giá trị |
| --- | --- |
| Cấu hình chạy | A, B, B-new, E-new, B-adapt, B\*, PPR, Popularity, LightCCF, CAGED; D-new, Q-new và nhánh LightCCF của mục 10 |
| Cặp so sánh đăng ký trước | B-new − A, E-new − B-new, B-new − B, B-adapt − B-new, B-new − LightCCF, B-new − CAGED, B\* − A, B\* − B-new; các cặp của mục 10 |
| File tham số | `results/thi_nghiem_2/tham_so_chot.json`, sinh bằng `python scripts/19_tham_so_chot.py` với cờ `--b-sao` (ngày 22/12/2026); B-adapt có mặt vì chiến lược (a) đạt điều kiện ở mục 3 |
| B\* (đăng ký ngày 22/12/2026, trước khi đóng băng) | B với β = 1, λ = 0: tham số của phân tích bổ sung đợt 1 (`results/kaggle_2026-12-12/bo_sung/`), chọn trên validation theo NDCG@10 nhóm thưa, nhưng tiêu chí đó đặt ra sau khi đã xem test 1. Không chọn lại gì; test 2 dùng để xác nhận hoặc bác bỏ kết luận của mục 5.5 báo cáo (B\* hơn A ở nhóm thưa). Trên validation B\* có NDCG@10 toàn bộ thấp hơn A, nên kết quả test 1 có thể không lặp lại |
| Bootstrap | 1.000 lần theo người dùng, khoảng tin cậy 95% |
| LightGCN | 3 lớp, lr 0.001, reg 0.0001, 50 epoch, seed 0, không early stopping |
| Commit đóng băng | commit đầu tiên có dòng này (xem `git log -1 --format=%H -- results/thi_nghiem_2/giao_thuc.md`); notebook test 2 nhúng mã commit này vào `tham_so_da_dong_bang.json`. Khi merge vào `main` phải giữ nguyên commit (merge commit, không squash) |
| Ngày chạy | ghi trong `REPORT_TN2_TEST.md` của lần chạy; chạy đúng một lần sau commit đóng băng |

## 9. Baseline năm 2025 (R12)

Ghi ngày 15/12/2026, trước khi chạy notebook R12.

| Mục | Giá trị |
| --- | --- |
| Mô hình | LightCCF (SIGIR 2025), CAGED (CIKM 2025); cài trong `aspectrec/cf.py` |
| Phần chung | dim 64, lr 0.001, reg 0.0001, batch 4096, seed 0, dừng sớm theo NDCG@10 validation như LightGCN |
| Lưới LightCCF | 3 lớp; τ ∈ {0.2; 0.24; 0.28} × α ∈ {0.5; 1; 5} |
| Lưới CAGED | 3 lớp; ε ∈ {0.001; 0.01; 0.1} × β ∈ {0; 1}; λ = 1, lr của VAE 0.0005, VAE ẩn 512–1024–512 |
| Quy tắc chọn | NDCG@10 toàn bộ trên validation cao nhất; hòa thì lấy cấu hình đứng trước trong lưới (giống cách chọn baseline ở đợt 1) |
| Học lại khi chấm | train + val (test 1) hoặc train + val + test (test 2), số epoch = epoch tốt nhất trên validation; CAGED phát lại lịch cập nhật đồ thị ghi ở validation |
| Test 1 | chấm một lần để so với Bảng 2; không chọn gì từ kết quả này |
| Cấu hình chọn (τ, α / ε, β, epoch, lịch cập nhật) | LightCCF: τ 0.28, α 5, 45 epoch. CAGED: ε 0.001, β 0, 50 epoch, cập nhật đồ thị ở epoch 5, 10, 15, 25 (`results/thi_nghiem_2/r12_baseline_2025/tham_so_r12.json`, chạy ngày 15/12/2026) |

## 10. Thí nghiệm chéo backbone (R13)

Ghi ngày 15/12/2026, sau khi có kết quả validation và test 1 của R12, **trước khi chạy notebook R13**. Không ai trong nhóm đã chạy PPR hay khía cạnh trên LightCCF.

**Câu hỏi (RQ5).** PPR và tín hiệu khía cạnh có còn cải thiện gợi ý khi gộp với một backbone học tương phản (LightCCF) không, hay mức cải thiện ở đợt 1 chỉ là bù cho điểm yếu của LightGCN?

| Mục | Giá trị |
| --- | --- |
| Nhánh A | LightGCN (cấu hình đã chốt) + PPR + khía cạnh: các cấu hình A, B-new, D-new, Q-new, E-new |
| Nhánh B | LightCCF + PPR + khía cạnh: LightCCF, LCCF-B, LCCF-D, LCCF-Q, LCCF-E (cùng công thức gộp, chỉ thay điểm của backbone) |
| Giữ nguyên | dữ liệu, cách chia, thành phần PPR và khía cạnh, xếp hạng trên toàn bộ sản phẩm (không có bước sinh ứng viên), bộ chấm, bootstrap |
| Tối ưu backbone LightCCF | lưới R12 (9 cấu hình) mở rộng thêm 9 cấu hình: τ ∈ {0.32; 0.36} × α ∈ {1; 5; 10} và τ ∈ {0.2; 0.24; 0.28} × α = 10. Chọn trên cả 18 cấu hình theo NDCG@10 validation; hòa thì lấy cấu hình đứng trước (9 cấu hình R12 đứng trước). Không mở rộng thêm lần nữa; nếu cấu hình chọn lại nằm ở mép thì ghi là giới hạn |
| Lý do mở rộng | cấu hình R12 chọn (τ 0.28, α 5) nằm ở mép lưới; LightGCN ở đợt 1 được chọn trong một lưới không chạm mép |
| Seed | cấu hình LightCCF đã chọn học với seed 0, 1, 2, dừng sớm theo validation như LightGCN ở R03 |
| Lưới gộp nhánh B | giống thí nghiệm 2: β ∈ {0.1; 0.3; 0.5; 1; 2; 4}, γ ∈ {0.1; 0.3; 0.5; 1}, λ ∈ {0.1; 0.3; 0.5}, k ∈ {1; 3}, chấm với cả 3 seed |
| Chọn tham số gộp | cả hai nhánh dùng **đúng quy trình R02 chốt** cho B-new và E-new (mục 2), áp cho mọi cấu hình B, D, D′ (Q), E của từng nhánh; notebook R13 chỉ xuất lưới, không chọn |
| Epoch khi chấm test 2 | LightCCF: epoch tốt nhất của seed 0 trên validation; baseline LightCCF của R12 dùng luôn cấu hình này |
| So sánh trong nhánh (test 2) | LCCF-B − LightCCF, LCCF-E − LCCF-B, LCCF-D − LCCF-Q; nhánh A: B-new − A, E-new − B-new, D-new − Q-new |
| So sánh giữa hai nhánh (test 2) | hiệu của hai hiệu, bootstrap ghép cặp theo người dùng: (LCCF-B − LightCCF) − (B-new − A) và (LCCF-E − LCCF-B) − (E-new − B-new) |
| Chỉ số | NDCG@10 và Recall@100, nhóm toàn bộ, thưa, dày |
| Dự đoán ghi trước | mức cải thiện của PPR trên LightCCF nhỏ hơn trên LightGCN (hiệu của hai hiệu âm), vì LightCCF đã tự tăng Recall@100 nhóm thưa khoảng 3 lần trên validation; khía cạnh không cải thiện ở cả hai nhánh |
| Cách đọc kết quả | test 2 nhỏ (3.206 người dùng) nên hiệu của hai hiệu có thể không có ý nghĩa thống kê; khi đó báo cáo "chưa đủ bằng chứng", không kết luận là "không khác nhau" |
| Cấu hình LightCCF chọn (τ, α, epoch theo seed) | τ 0.36, α 10 (nằm ở mép lưới mở rộng: ghi là giới hạn, không mở rộng thêm); epoch tốt nhất 45, 60, 45 với seed 0, 1, 2; test 2 học lại 45 epoch. Cấu hình này thay cấu hình R12 (τ 0.28, α 5) cho baseline LightCCF (`results/thi_nghiem_2/r13_cross_backbone/lightccf_chon.json`, chạy ngày 15/12/2026) |
| Tham số gộp đã chọn (chiến lược (a) của mục 2, ngày 22/12/2026) | Nhánh LightGCN: D-new γ 0.1, k 3; Q-new γ 0.1, k 3. Nhánh LightCCF: LCCF-B β 0.1; LCCF-D γ 0.3, k 1; LCCF-Q γ 0.1, k 1; LCCF-E β 0.1, γ 0.1, λ 0.1, k 1. Không có tổ hợp nào hòa. Nguồn: `scripts/19_tham_so_chot.py` đọc `tn2_val/fusion_val_seed*.csv` và `r13_cross_backbone/fusion_val_lccf_seed*.csv` |
