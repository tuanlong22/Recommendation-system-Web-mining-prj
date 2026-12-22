# 3. Baseline

> Cập nhật ngày 22/12/2026: thêm hai baseline năm 2025 (LightCCF, CAGED) từ `results/thi_nghiem_2/r12_baseline_2025/` (R12). Ba mô hình cũ lấy từ `results/kaggle_2026-12-12/baseline_val.csv` và `bang2_test.csv`.

## 3.1. Năm mô hình

**Popularity.** Xếp sản phẩm theo số lượt tương tác trong dữ liệu học; mọi người dùng nhận cùng một danh sách, trừ những sản phẩm họ đã mua. Đây là mốc dưới tự nhiên. Ở nhóm thưa, Popularity luôn ra 0, vì không sản phẩm thưa nào lọt vào nhóm phổ biến nhất.

**BPR-MF** (Rendle và cộng sự, 2009). Mỗi người dùng và mỗi sản phẩm có một vector 64 chiều; điểm là tích vô hướng của hai vector. Mô hình học bằng loss BPR: với mỗi lượt mua (u, i), lấy ngẫu nhiên một sản phẩm j mà u chưa mua, rồi đẩy điểm của i lên trên điểm của j.

**LightGCN** (He và cộng sự, 2020). Vector của người dùng và sản phẩm được lan truyền K bước trên đồ thị người dùng–sản phẩm đã chuẩn hóa. Theo đúng bài báo, mô hình không có ma trận biến đổi và hàm kích hoạt. Vector cuối là trung bình của các lớp 0..K, và loss vẫn là BPR. Nhờ lan truyền, một sản phẩm ít tương tác vẫn nhận được thông tin từ những người dùng và sản phẩm ở xa hơn một bước.

**LightCCF** (Zhang và cộng sự, SIGIR 2025). Giữ nguyên bộ mã hóa của LightGCN và thêm một loss tương phản gom láng giềng (NA) với nhiệt độ τ và trọng số α, để các nút kề nhau trong đồ thị có vector gần nhau. Mô hình được thiết kế cho dữ liệu rất thưa; embedding khởi tạo theo Xavier như code chính thức.

**CAGED** (Que và cộng sự, CIKM 2025). Cũng dựa trên LightGCN nhưng trọng số của các cạnh láng giềng do một VAE có điều kiện ước lượng, và đồ thị được cập nhật dần theo hệ số động lượng ε để giảm thiên lệch độ phổ biến.

## 3.2. Cài đặt

Bốn mô hình học được (BPR-MF, LightGCN, LightCCF, CAGED) viết bằng PyTorch trong `aspectrec/cf.py`, khoảng 370 dòng, thay vì dùng thư viện RecBole. Có ba lý do:
- Giữ đúng cách chia theo thời gian của đề tài.
- Dùng **cùng một bộ chấm** (`aspectrec/evaluate.py`) cho baseline và cho mọi cấu hình của hệ thống đề xuất.
- Lấy được vector đã học ra để gộp điểm ở mục 4.5.

Phần lan truyền của LightGCN có test so với phép nhân ma trận dày. Một test khác kiểm tra mô hình học được cấu trúc cụm cài sẵn trong dữ liệu giả; cả hai chạy trên CI. LightCCF và CAGED cũng có test riêng trong `tests/test_cf_torch.py`.

Hai baseline năm 2025 được cài lại theo bài báo và code chính thức; chỗ hai nguồn khác nhau thì theo code, trừ một điểm: code gốc của CAGED cập nhật đồ thị khi Recall@20 trên tập test tăng, còn ở đây điều kiện là NDCG@10 validation tăng như bài báo. Khi học lại với số epoch cố định, CAGED phát lại đúng các epoch cập nhật đã ghi trên validation. Kích thước vector giữ 64 cho cả hai (CAGED gốc dùng 256), LightCCF dùng 3 lớp. Hai mô hình này chỉ chấm test 1 một lần để so sánh, không dùng kết quả test 1 để chọn gì.

| Thiết lập | Giá trị |
| --- | --- |
| Kích thước vector | 64 |
| Tối ưu | Adam, batch 4.096, một mẫu âm lấy đều cho mỗi lượt mua |
| Điều chuẩn | L2 trên vector gốc, hệ số reg |
| Dừng sớm | Chấm NDCG@10 validation sau mỗi 5 epoch; dừng khi 6 lần liên tiếp không tăng; giữ bản tốt nhất |
| Lưới thử | BPR-MF: lr ∈ {10⁻³, 5·10⁻³} × reg ∈ {10⁻⁴, 10⁻⁵}. LightGCN: số lớp ∈ {2, 3} × reg ∈ {10⁻⁴, 10⁻⁵}, lr 10⁻³. LightCCF: τ ∈ {0,2; 0,24; 0,28} × α ∈ {0,5; 1; 5}. CAGED: ε ∈ {0,001; 0,01; 0,1} × β ∈ {0; 1}, λ = 1, VAE ẩn 512–1024–512 |
| Phần cứng | GPU T4 trên Kaggle; đợt 1 mỗi cấu hình 2–7 phút, R12 chạy cả lưới hai mô hình mới trong 91 phút |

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
| **LightCCF, τ = 0,28, α = 5** | 45 | **0,0106** | 0,0247 | 0,0576 | 0,0206 | **0,0128** | 11.002 |
| **CAGED, ε = 0,001, β = 0** | 50 | **0,0084** | 0,0182 | 0,0489 | 0,0168 | **0,0041** | 9.772 |

Mỗi mô hình lấy cấu hình có NDCG@10 validation cao nhất (in đậm). Hai cấu hình LightGCN 3 lớp gần như trùng nhau, nên mức điều chuẩn ít ảnh hưởng ở đây. Với LightCCF, cả 9 cấu hình đều hơn LightGCN; cấu hình được chọn nằm ở mép lưới (τ = 0,28 và α = 5 đều là giá trị lớn nhất), nên có thể còn cấu hình tốt hơn ngoài lưới. R13 mở rộng lưới thêm 9 cấu hình (τ đến 0,36, α đến 10) và chọn τ = 0,36, α = 10, vẫn ở mép lưới; test 2 dùng cấu hình này (mục 5.8.6). CAGED gần trùng LightGCN; ε lớn hơn làm kém đi, còn β không ảnh hưởng. Toàn bộ lưới ở `lightccf_val.csv`, `caged_val.csv`; cấu hình chọn ở `chon_val.csv` (cùng thư mục `results/thi_nghiem_2/r12_baseline_2025/`).

## 3.4. Kết quả trên test 1

Sau khi chọn, các mô hình được học lại trên train + validation với đúng số epoch đã chọn (LightGCN 50, BPR-MF 115, LightCCF 45, CAGED 50 và phát lại lịch cập nhật đồ thị ở epoch 5, 10, 15, 25), không dừng sớm, rồi chấm test 1 một lần. Với LightCCF và CAGED, đây là lần chấm để so sánh, không chọn gì từ kết quả.

| Mô hình | NDCG@10 / Recall@20 / Recall@100, toàn bộ | Thưa | Dày | Trúng top-10, thưa |
| --- | --- | --- | --- | --- |
| Popularity | 0,0034 / 0,0086 / 0,0331 | 0,0000 / 0,0000 / 0,0000 | 0,0063 / 0,0177 / 0,0686 | 0 |
| BPR-MF | 0,0018 / 0,0047 / 0,0149 | 0,0000 / 0,0002 / 0,0007 | 0,0034 / 0,0096 / 0,0326 | 0 |
| LightGCN | 0,0086 / 0,0198 / 0,0535 | 0,0001 / 0,0008 / 0,0017 | 0,0170 / 0,0418 / 0,1129 | 1 |
| LightCCF | 0,0105 / 0,0240 / 0,0576 | 0,0003 / 0,0017 / 0,0117 | 0,0203 / 0,0504 / 0,1166 | 4 |
| CAGED | 0,0087 / 0,0200 / 0,0538 | 0,0001 / 0,0008 / 0,0017 | 0,0171 / 0,0422 / 0,1138 | 1 |

Nguồn: Popularity, BPR-MF, LightGCN từ `results/kaggle_2026-12-12/bang2_test.csv`; LightCCF, CAGED từ `results/thi_nghiem_2/r12_baseline_2025/test1_r12.csv`. Recall@20 theo nhóm của hai mô hình mới tính từ file chỉ số theo người dùng `*_test1_per_user.csv.gz`.

## 3.5. Nhận xét

**LightGCN gấp 2,5 lần Popularity, còn BPR-MF kém cả Popularity.** Mình đã xem đường học của cả bốn cấu hình BPR-MF: NDCG@10 validation lên đỉnh rồi giảm dần, nên không phải do dừng quá sớm. Mình nghĩ lý do là dữ liệu quá thưa: trung bình mỗi người dùng chỉ có khoảng 6 lượt tương tác, và 58% sản phẩm chỉ có một lượt. Phân rã ma trận chỉ học từ quan hệ trực tiếp thì gần như không có gì để học với những sản phẩm này. LightGCN lan truyền 3 bước nên tận dụng được quan hệ gián tiếp, và 3 lớp tốt hơn 2 lớp cũng khớp với cách giải thích đó.

**LightCCF mạnh hơn LightGCN; CAGED thì không.** Trên validation, LightCCF đạt NDCG@10 0,0106 so với 0,0083 của LightGCN (+28%) và Recall@100 nhóm thưa 0,0128 so với 0,0041 (gấp 3,1 lần); cả 9 cấu hình LightCCF đều hơn LightGCN. Trên test 1 mức chênh giữ nguyên: NDCG@10 0,0105 so với 0,0086, Recall@100 nhóm thưa 0,0117 so với 0,0017. CAGED gần như trùng LightGCN (validation 0,0084, test 1 0,0087), và cấu hình ε lớn hơn còn kém đi. Cấu hình LightCCF tốt nhất trên lưới R12 nằm ở mép lưới (τ = 0,28, α = 5); R13 mở rộng lưới thêm 9 cấu hình và chọn τ = 0,36, α = 10, vẫn ở mép lưới. Thứ hạng trung vị của sản phẩm thưa đúng của LightCCF lại kém hơn LightGCN (11.002 so với 9.716 trên validation): mô hình đưa được nhiều sản phẩm thưa vào top-100 hơn nhưng đẩy phần còn lại xuống sâu hơn. Trên test 2, LightCCF (τ = 0,36, α = 10) vẫn mạnh nhất trong các baseline và CAGED vẫn gần trùng LightGCN (mục 5.8.6).

**Hầu hết baseline gần như không gợi ý được sản phẩm thưa** (giả thuyết H1 đúng với Popularity, BPR-MF, LightGCN và CAGED). NDCG@10 nhóm thưa gần bằng 0 với bốn mô hình này; trên test 1 chúng trúng 0–1 lượt trong 6.590 lượt mua sản phẩm thưa. LightGCN tuy vậy đã kéo thứ hạng trung vị của sản phẩm thưa đúng từ khoảng 20 nghìn (Popularity) về khoảng 10 nghìn. LightCCF là baseline duy nhất có tín hiệu rõ ở nhóm thưa: Recall@100 thưa 0,0117 trên test 1 (LightGCN 0,0017), trúng 4 lượt top-10 so với 1, nhưng NDCG@10 nhóm thưa vẫn dưới 0,001 và thứ hạng trung vị là 10.707. Khoảng trống để hệ thống đề xuất lấp vẫn còn, và mốc so sánh mới là LightCCF chứ không chỉ LightGCN.
