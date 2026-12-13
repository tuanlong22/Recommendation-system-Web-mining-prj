# R07: β theo độ thưa của người dùng (validation, thí nghiệm 2)

Chạy ngày 13/12/2026 bằng `python scripts/16_beta_theo_nhom.py data/w18_all_end0331 results/thi_nghiem_2/tn2_val`. Đầu vào là chỉ số theo người dùng của A và B (λ = 0) trên validation, 3 seed LightGCN (`results/thi_nghiem_2/tn2_val/per_user_val_seed*.csv.gz`). Script không đọc test 1 hay test 2. Quy tắc được ghi trước trong `results/thi_nghiem_2/giao_thuc.md`, mục 3.

## Kết luận

β theo nhóm người dùng chỉ đạt điều kiện đăng ký trước khi chọn bằng **chiến lược (a)**, NDCG@10 toàn bộ, và vừa đủ ngưỡng: B-adapt hơn B một β ở 15/20 lần chia đôi, trung bình +0,0001 NDCG@10 (khoảng +1%). Với chiến lược (b) và (c), cả ba nhóm đều chọn β = 4, giống hệt khi dùng một β cho mọi người, nên B-adapt không thêm gì (0/20 lần chia hơn). Vì vậy việc có dùng B-adapt trên test 2 hay không phụ thuộc vào chiến lược R02 chốt.

| Chiến lược | β cho nhóm ≤ 3 / 4–5 / ≥ 6 | β một cho mọi người | Số lần B-adapt hơn (trên 20) | Đạt điều kiện |
| --- | --- | --- | --- | --- |
| (a) NDCG@10 toàn bộ | 0 / 0,1 / 0,3 | 0,3 | 15 | có, vừa đủ |
| (b) Recall@100 nhóm thưa | 4 / 4 / 4 | 4 | 0 | không |
| (c) J, α = 0,5 | 4 / 4 / 4 | 4 | 0 | không |

Nguồn: `tom_tat.json`, `danh_gia_chia_doi.csv`.

## Quan sát từ đường β theo nhóm (`duong_beta_theo_nhom.csv`)

- **Ngược với giả định ban đầu của kế hoạch.** Mình từng nghĩ người dùng ít tương tác cần nhiều PPR hơn. Theo NDCG@10 toàn bộ thì ngược lại: nhóm ≤ 3 tương tác không được lợi gì từ PPR (β = 0 tốt nhất, NDCG@10 giảm đều khi tăng β), còn nhóm ≥ 6 được lợi nhiều nhất (NDCG@10 từ 0,0085 lên 0,0093 ở β = 0,3). Một cách giải thích có thể: người dùng có ít tương tác chỉ có vài cạnh trong đồ thị, nên bước đi ngẫu nhiên từ họ nhanh chóng trôi về sản phẩm phổ biến.
- **Recall@100 nhóm thưa tăng theo β ở mọi nhóm**, chưa thấy điểm dừng ở β = 4. Nhóm ≥ 6 gần như không bao giờ trúng sản phẩm thưa khi chỉ dùng LightGCN (Recall@100 nhóm thưa 0,0006).

## Điều cần chuyển cho R02 (Dương)

- **Chiến lược (b) chọn β = 4, lại đúng mép lưới.** Recall@100 nhóm thưa vẫn tăng tiếp: PPR đứng riêng (β tiến tới vô cùng) đạt 0,0154 so với 0,0127 của β = 4 (seed 0, `results/thi_nghiem_2/tn2_val/fusion_val_seed0.csv`).
- **Mục tiêu J chuẩn hóa theo tỷ lệ với A nên nghiêng hẳn về nhóm thưa.** Recall@100 nhóm thưa của A rất nhỏ, nên tỷ lệ này dễ vượt 3, trong khi tỷ lệ NDCG@10 nhóm dày không bao giờ vượt quá khoảng 1,1. Kết quả là (c) chọn giống (b). R02 cần bàn điểm này khi chốt chiến lược. Theo giao thức, α không được đổi sau khi đã thấy lưới.

## Thay đổi so với quy tắc ban đầu (đều làm trước khi xem kết quả theo nhóm)

1. **Ranh giới nhóm.** Ranh giới phân vị 33/67 bị suy biến (5 và 6) vì số tương tác dồn ở 5, nên đổi sang ≤ 3, 4–5, ≥ 6.
2. **Chuẩn hóa J.** J được chuẩn hóa bằng giá trị của A trên toàn bộ validation thay vì trong từng nhóm, vì trong một nửa dữ liệu A có lúc không trúng sản phẩm thưa nào và gây lỗi chia cho 0.
