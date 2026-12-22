# R02: ba chiến lược chọn β trên validation (thí nghiệm 2)

Chạy ngày 22/12/2026 bằng `python scripts/17_chon_beta.py results/thi_nghiem_2/tn2_val`. Đầu vào là lưới gộp điểm trên validation với 3 seed LightGCN (`results/thi_nghiem_2/tn2_val/fusion_val_seed*.csv`), β ∈ {0,1; 0,3; 0,5; 1; 2; 4}, λ = 0. Script không đọc test 1 hay test 2. Quy tắc ghi trước trong `results/thi_nghiem_2/giao_thuc.md`, mục 2: α = 0.5, hòa thì chọn β nhỏ hơn, chỉ số lấy trung bình qua 3 seed.

## Kết luận

Nhóm chọn **chiến lược (a), NDCG@10 toàn bộ**: β = 0,3 cho B-new (λ = 0) và β = 0,1, γ = 0,1, λ = 0,1, k = 1 cho E-new.

| Chiến lược | Tiêu chí | β chọn | NDCG@10 toàn bộ | NDCG@10 dày | Recall@100 thưa | Lượt trúng thưa | E-new |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) | NDCG@10 toàn bộ | 0,3 | **0,0088** | 0,0175 | 0,0071 | 7,0 | β 0,1 · γ 0,1 · λ 0,1 · k 1 |
| (b) | Recall@100 nhóm thưa | 4 | 0,0061 | 0,0115 | 0,0134 | 21,3 | β 4 · γ 0,1 · λ 0,1 · k 1 |
| (c) | J, α = 0,5 | 4 | 0,0061 | 0,0115 | 0,0134 | 21,3 | β 4 · γ 0,1 · λ 0,1 · k 1 |

Nguồn: `so_sanh_chien_luoc.csv`, `tom_tat.json`. Hình: `hinh_beta.png` (nguồn `hinh_beta.html`, sinh bằng script, chụp bằng Chrome headless cửa sổ 1100×360, hệ số 2).

## Quan sát

- **Chiến lược (a) chọn được β nằm trong lưới nhưng đỉnh rất phẳng.** β = 0,3 có NDCG@10 toàn bộ 0,008825, β = 0,1 có 0,008802, chênh 0,00002. Chọn theo từng seed: seed 0 chọn 0,1 còn seed 1 và 2 chọn 0,3. Vì vậy β = 0,3 không thật sự tách khỏi β = 0,1; chỉ là giá trị tốt nhất của trung bình 3 seed theo quy tắc đăng ký trước.
- **Chiến lược (b) dừng ở mép lưới.** Recall@100 nhóm thưa vẫn tăng tới β = 4 (0,0134, gần gấp 3 lần A 0,0047); PPR đứng riêng còn cao hơn nữa, nên lưới chưa xác định được điểm tối ưu cho mục tiêu này. Đổi lại, NDCG@10 nhóm dày giảm 33% (0,0171 xuống 0,0115).
- **J (α = 0,5) trên thực tế trùng (b).** J chuẩn hóa theo tỷ lệ với A nên ở β = 4 thành phần nhóm dày chỉ còn 0,67 trong khi thành phần nhóm thưa là 2,88; giảm độ chính xác nhóm dày mất rất ít điểm J. α đã chốt trước khi xem lưới nên không đổi; đây là nhận xét về cách chuẩn hóa, ghi vào báo cáo.
- Với chiến lược (a), B-adapt của R07 đạt điều kiện đăng ký trước (15/20 lần chia đôi người dùng, `results/thi_nghiem_2/r07_beta_theo_nhom/tom_tat.json`), nên test 2 dùng thêm cấu hình B-adapt với β theo nhóm ≤ 3 / 4–5 / ≥ 6 là 0 / 0,1 / 0,3.

## Ghi chú kỹ thuật

- J tính theo từng seed rồi lấy trung bình qua 3 seed (cùng cách làm với R07).
- E-new chọn trong toàn bộ tổ hợp cấu hình E theo đúng tiêu chí của từng chiến lược, cùng quy tắc hòa.
- Hình dùng thang log cho trục β để β nhỏ không bị dồn về một chỗ; β = 0 (A) đặt ở vị trí -0,1 để nằm đầu trục.
