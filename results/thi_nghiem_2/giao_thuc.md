# Giao thức thí nghiệm 2

File này ghi **mọi lựa chọn trước khi chạy test 2** (tháng 4/2023). Quy tắc chung nằm ở `docs/KE_HOACH_THI_NGHIEM_2.md`, mục 2. Mỗi mục được điền và commit **trước** khi người phụ trách xem kết quả mà mục đó dùng để quyết định. Ô `[CHƯA ĐIỀN]` là ô còn trống.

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
| F1 trên G2: v3 / v4 | [CHƯA ĐIỀN] |
| Phiên bản dùng cho test 2 | [CHƯA ĐIỀN] |

## 5. Hồ sơ khía cạnh (R06)

| Mục | Giá trị |
| --- | --- |
| Biến thể đưa vào chấm trên validation | [CHƯA ĐIỀN] |
| Biến thể được chọn (theo quy tắc chọn của mục 2) | [CHƯA ĐIỀN] |

## 6. So sánh mô hình Opinion Mining (R11)

| Mục | Giá trị |
| --- | --- |
| Commit của file prompt (trước khi chạy test cũ và G2) | [CHƯA ĐIỀN] |
| Có thử bản lai trong E-new không | [CHƯA ĐIỀN] |

## 7. Lời giải thích (R08)

| Mục | Giá trị |
| --- | --- |
| Phiên bản bộ lọc (commit) | [CHƯA ĐIỀN] |

## 8. Chạy test 2 (R10)

> **Ghi nhận sự cố (13/12/2026).** Khi giả lập notebook test 2 trên máy để kiểm tra code (LightGCN dùng embedding ngẫu nhiên), bộ giả lập đọc nhầm tập test 2 thật. Người chạy giả lập đã thấy chỉ số của Popularity trên test 2 và mức trùng top-20 giữa PPR và Popularity trên 100 người dùng; dòng độ chính xác của PPR có trong đầu ra nhưng không được đọc. Không tham số nào được chọn từ các số này: Popularity không có tham số, λ của PPR đã cố định. Đầu ra giả lập đã bị xóa, không có số nào được ghi vào `results/`. Từ nay bộ giả lập thay test 2 bằng dữ liệu giả.


| Mục | Giá trị |
| --- | --- |
| Cấu hình chạy | A, B, B-new, E-new, B-adapt (nếu có), PPR, Popularity |
| Cặp so sánh đăng ký trước | B-new − A, E-new − B-new, B-new − B; thêm B-adapt − B-new nếu có |
| Bootstrap | 1.000 lần theo người dùng, khoảng tin cậy 95% |
| LightGCN | 3 lớp, lr 0.001, reg 0.0001, 50 epoch, seed 0, không early stopping |
| Commit đóng băng | [CHƯA ĐIỀN] |
| Ngày chạy | [CHƯA ĐIỀN] |
