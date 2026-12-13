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
| Chiến lược được chọn | [CHƯA ĐIỀN] |
| β cho B-new (và λ) | [CHƯA ĐIỀN] |
| β, γ, λ, k cho E-new | [CHƯA ĐIỀN] |
| Commit ghi α | commit đầu tiên chứa file này |

## 3. β thích ứng theo người dùng (R07)

| Mục | Giá trị |
| --- | --- |
| Cách chia người dùng | 3 nhóm theo số tương tác trong train, ranh giới phân vị 33 và 67 |
| β cho từng nhóm | [CHƯA ĐIỀN] |
| Có dùng B-adapt trên test 2 không | [CHƯA ĐIỀN] |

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

| Mục | Giá trị |
| --- | --- |
| Cấu hình chạy | A, B, B-new, E-new, B-adapt (nếu có), PPR, Popularity |
| Cặp so sánh đăng ký trước | B-new − A, E-new − B-new, B-new − B; thêm B-adapt − B-new nếu có |
| Bootstrap | 1.000 lần theo người dùng, khoảng tin cậy 95% |
| LightGCN | 3 lớp, lr 0.001, reg 0.0001, 50 epoch, seed 0, không early stopping |
| Commit đóng băng | [CHƯA ĐIỀN] |
| Ngày chạy | [CHƯA ĐIỀN] |
