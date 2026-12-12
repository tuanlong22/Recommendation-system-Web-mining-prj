# 3. Baseline

> Bản nháp, viết ngày 12/12/2026. Kết quả lấy từ `results/kaggle_2026-12-12/baseline_val.csv` và `bang2_test.csv`.

## 3.1. Ba mô hình

**Popularity.** Xếp sản phẩm theo số lượt tương tác trong dữ liệu học; mọi người dùng nhận cùng một danh sách, trừ những sản phẩm họ đã mua. Đây là mốc dưới tự nhiên. Ở nhóm thưa, Popularity luôn ra 0, vì không sản phẩm thưa nào lọt vào nhóm phổ biến nhất.

**BPR-MF** (Rendle và cộng sự, 2009). Mỗi người dùng và mỗi sản phẩm có một vector 64 chiều; điểm là tích vô hướng của hai vector. Mô hình học bằng loss BPR: với mỗi lượt mua (u, i), lấy ngẫu nhiên một sản phẩm j mà u chưa mua, rồi đẩy điểm của i lên trên điểm của j.

**LightGCN** (He và cộng sự, 2020). Vector của người dùng và sản phẩm được lan truyền K bước trên đồ thị người dùng–sản phẩm đã chuẩn hóa. Theo đúng bài báo, mô hình không có ma trận biến đổi và hàm kích hoạt. Vector cuối là trung bình của các lớp 0..K, và loss vẫn là BPR. Nhờ lan truyền, một sản phẩm ít tương tác vẫn nhận được thông tin từ những người dùng và sản phẩm ở xa hơn một bước.

## 3.2. Cài đặt

Hai mô hình học được viết bằng PyTorch trong `aspectrec/cf.py`, khoảng 150 dòng, thay vì dùng thư viện RecBole. Có ba lý do:
- Giữ đúng cách chia theo thời gian của đề tài.
- Dùng **cùng một bộ chấm** (`aspectrec/evaluate.py`) cho baseline và cho mọi cấu hình của hệ thống đề xuất.
- Lấy được vector đã học ra để gộp điểm ở mục 4.5.

Phần lan truyền của LightGCN có test so với phép nhân ma trận dày. Một test khác kiểm tra mô hình học được cấu trúc cụm cài sẵn trong dữ liệu giả; cả hai chạy trên CI.

| Thiết lập | Giá trị |
| --- | --- |
| Kích thước vector | 64 |
| Tối ưu | Adam, batch 4.096, một mẫu âm lấy đều cho mỗi lượt mua |
| Điều chuẩn | L2 trên vector gốc, hệ số reg |
| Dừng sớm | Chấm NDCG@10 validation sau mỗi 5 epoch; dừng khi 6 lần liên tiếp không tăng; giữ bản tốt nhất |
| Lưới thử | BPR-MF: lr ∈ {10⁻³, 5·10⁻³} × reg ∈ {10⁻⁴, 10⁻⁵}. LightGCN: số lớp ∈ {2, 3} × reg ∈ {10⁻⁴, 10⁻⁵}, lr 10⁻³ |
| Phần cứng | GPU T4 trên Kaggle; mỗi cấu hình 2–7 phút |

## 3.3. Kết quả trên validation

| Cấu hình | Epoch tốt nhất | NDCG@10 | Recall@20 | Recall@100 | NDCG@10 dày | Recall@100 thưa | Thứ hạng trung vị, thưa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | — | 0,0040 | 0,0087 | 0,0268 | 0,0076 | 0,0000 | 20.335 |
| BPR-MF, lr 10⁻³, reg 10⁻⁴ | 90 | 0,0016 | 0,0043 | 0,0131 | 0,0030 | 0,0004 | 28.320 |
| **BPR-MF, lr 10⁻³, reg 10⁻⁵** | 115 | **0,0017** | 0,0042 | 0,0128 | 0,0031 | 0,0004 | 27.867 |
| BPR-MF, lr 5·10⁻³, reg 10⁻⁴ | 35 | 0,0015 | 0,0039 | 0,0127 | 0,0028 | 0,0010 | 28.416 |
| BPR-MF, lr 5·10⁻³, reg 10⁻⁵ | 25 | 0,0015 | 0,0036 | 0,0126 | 0,0028 | 0,0003 | 28.977 |
| LightGCN 2 lớp, reg 10⁻⁴ | 25 | 0,0080 | 0,0163 | 0,0433 | 0,0160 | 0,0021 | 10.654 |
| LightGCN 2 lớp, reg 10⁻⁵ | 20 | 0,0080 | 0,0161 | 0,0429 | 0,0160 | 0,0019 | 10.851 |
| **LightGCN 3 lớp, reg 10⁻⁴** | 50 | **0,0083** | 0,0179 | 0,0490 | 0,0168 | 0,0041 | 9.716 |
| LightGCN 3 lớp, reg 10⁻⁵ | 50 | 0,0083 | 0,0179 | 0,0490 | 0,0168 | 0,0041 | 9.732 |

Mỗi mô hình lấy cấu hình có NDCG@10 validation cao nhất (in đậm). Hai cấu hình LightGCN 3 lớp gần như trùng nhau, nên mức điều chuẩn ít ảnh hưởng ở đây.

## 3.4. Kết quả trên test

Sau khi chọn, LightGCN và BPR-MF được học lại trên train + validation với đúng số epoch đã chọn (50 và 115), không dừng sớm, rồi chấm test một lần.

| Mô hình | NDCG@10 / Recall@20 / Recall@100, toàn bộ | Thưa | Dày | Trúng top-10, thưa |
| --- | --- | --- | --- | --- |
| Popularity | 0,0034 / 0,0086 / 0,0331 | 0,0000 / 0,0000 / 0,0000 | 0,0063 / 0,0177 / 0,0686 | 0 |
| BPR-MF | 0,0018 / 0,0047 / 0,0149 | 0,0000 / 0,0002 / 0,0007 | 0,0034 / 0,0096 / 0,0326 | 0 |
| LightGCN | 0,0086 / 0,0198 / 0,0535 | 0,0001 / 0,0008 / 0,0017 | 0,0170 / 0,0418 / 0,1129 | 1 |

## 3.5. Nhận xét

**LightGCN gấp 2,5 lần Popularity, còn BPR-MF kém cả Popularity.** Mình đã xem đường học của cả bốn cấu hình BPR-MF: NDCG@10 validation lên đỉnh rồi giảm dần, nên không phải do dừng quá sớm. Mình nghĩ lý do là dữ liệu quá thưa: trung bình mỗi người dùng chỉ có khoảng 6 lượt tương tác, và 58% sản phẩm chỉ có một lượt. Phân rã ma trận chỉ học từ quan hệ trực tiếp thì gần như không có gì để học với những sản phẩm này. LightGCN lan truyền 3 bước nên tận dụng được quan hệ gián tiếp, và 3 lớp tốt hơn 2 lớp cũng khớp với cách giải thích đó.

**Mọi baseline đều thất bại ở nhóm thưa** (giả thuyết H1 đúng). NDCG@10 ở nhóm thưa gần bằng 0 với cả ba mô hình. LightGCN tuy vậy đã kéo thứ hạng trung vị của sản phẩm thưa đúng từ khoảng 20 nghìn (Popularity) về khoảng 10 nghìn. Tức là mô hình có tín hiệu, chỉ chưa đủ mạnh để đưa sản phẩm thưa vào top-10. Đây là khoảng trống hệ thống đề xuất muốn lấp.
