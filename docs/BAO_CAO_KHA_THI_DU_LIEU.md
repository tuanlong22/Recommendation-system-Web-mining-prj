# Báo cáo khả thi phần dữ liệu — đề xuất BTL AspectRec

Ngày chạy: 10/12/2026 · Dữ liệu: Amazon Reviews 2023, `Cell_Phones_and_Accessories` (file review đầy đủ, tải từ Hugging Face `McAuley-Lab/Amazon-Reviews-2023`) · Mã: thư mục `scripts/`

## 1. Kết luận

**Khả thi, nhưng cần sửa 6 điểm trong đề xuất trước khi bắt đầu.** Dữ liệu đủ lớn cho nhóm thưa, độ phủ hồ sơ khía cạnh cao hơn nhiều so với ngưỡng rủi ro 30%. Ba vấn đề thật sự cần xử lý là phần đuôi dữ liệu bị thu thập thiếu, việc lấy mẫu người dùng làm sai nhóm "thưa", và metric trên nhóm thưa rất nhỏ nên H4 khó đạt ý nghĩa thống kê.

| Giả định trong đề xuất | Kết quả kiểm tra | Đánh giá |
| --- | --- | --- |
| [GĐ] Cửa sổ 18 tháng đủ 10–15k người dùng ≥ 5 tương tác | 32.655 người dùng (42.939 nếu cắt tại 31/3/2023) | Đạt, dư — không cần lấy mẫu |
| Nhóm thưa có đủ mẫu test | 6.590 tương tác, \|U_thưa\| = 4.718 (cấu hình khuyến nghị) | Đạt |
| Độ phủ hồ sơ sản phẩm nhóm thưa ≥ 30% | 71,2% có hồ sơ, 59,7% có ít nhất một s_i(a) ≠ 0 (đã bỏ từ khóa "case") | Đạt rõ |
| Opinion Mining chạy CPU trong vài phút | 262k review train, bản regex chạy ~2 phút; spaCy sẽ lâu hơn (ước 10–20 phút với `nlp.pipe`) | Đạt |
| Bộ gold Hu & Liu điện thoại hữu ích | Chỉ 40 review, 338 nhãn, phần lớn nhãn ngoài 8 khía cạnh | Chỉ dùng phụ |
| S_Aspect mang tín hiệu cá nhân hóa | AUC 0,645 trên nhóm thưa, nhưng prior chất lượng không cá nhân hóa đạt 0,668 | **Chưa chứng minh được** — cần thêm ablation |

## 2. Số liệu chính

### 2.1. Toàn bộ file

- 20.812.945 review → 20.560.480 cặp (người dùng, sản phẩm) sau khi khử trùng lặp; 11,6 triệu người dùng, 1,29 triệu sản phẩm; từ 1998 đến 12/9/2023.
- **Phần đuôi bị thu thập thiếu:** mỗi tháng ~190–230k tương tác cho đến 3/2023, sau đó tụt còn 132k (4/2023), 77k, 50k, 42k, 28k và 1,9k (9/2023).

Số người dùng có ≥ 5 tương tác theo cửa sổ:

| Cửa sổ | Tương tác trong cửa sổ | Người dùng ≥ 5 | Tương tác của họ |
| --- | --- | --- | --- |
| 12 tháng | 1,73M | 19.743 | 170k |
| **18 tháng** | 2,87M | **32.655** | 262k |
| 24 tháng | 4,00M | 48.470 | 371k |
| 36 tháng | 7,03M | 102.555 | 743k |

### 2.2. So sánh ba cấu hình tiền xử lý

| | A. Như đề xuất | B. Không lấy mẫu | **C. Khuyến nghị** |
| --- | --- | --- | --- |
| Cửa sổ | 18 tháng tới 12/9/2023 | 18 tháng tới 12/9/2023 | **1/10/2021 → 31/3/2023** |
| Người dùng | 15.000 (lấy mẫu) | 32.655 | **42.939** |
| Sản phẩm / tương tác | 43.804 / 121k | 68.234 / 262k | **87.521 / 328k** |
| Val / test kéo dài | 27/2–25/3 (1 tháng) / 25/3–12/9 (**6 tháng, đuôi thưa**) | như A | **21/1–27/2 / 27/2–31/3** |
| Sản phẩm train thuộc nhóm thưa | 88,6% | 85,0% | 86,8% |
| Test: tương tác → SP thưa / dày / chưa xuất hiện | 29% / 31% / 40% | 20% / 46% / 34% | **23% / 45% / 33%** |
| Test: \|U_thưa\| | 1.657 | 2.727 | **4.718** |
| SP "thưa" trong mẫu nhưng có > 50 tương tác thật | **14,8%** | 6,9% | 5,9% |

Đặc điểm cấu hình C: mỗi người dùng có trung vị 6 tương tác; 57,8% sản phẩm chỉ có 1 tương tác; mỗi review có trung vị 30 từ, 14% review ≤ 5 từ; 66,9% là 5 sao.

### 2.3. Độ lớn của metric (Popularity trên val, cấu hình C)

| Nhóm | \|U_g\| | Recall@10 | Recall@20 | NDCG@10 |
| --- | --- | --- | --- | --- |
| Toàn bộ | 12.036 | 0,0058 | 0,0087 | 0,0040 |
| Thưa | 4.496 | 0 | 0 | 0 |
| Dày | 7.350 | 0,0116 | 0,0179 | 0,0076 |

### 2.4. Opinion Mining — ước lượng nhanh

Ước lượng này chỉ dùng từ khóa gốc của bảng 4.2 (chưa mở rộng bằng danh từ phổ biến), tách từ bằng regex và cửa sổ ±5 từ có xử lý phủ định, chạy trên 262k review train.

| | Có "case" | Bỏ "case" |
| --- | --- | --- |
| Review có ≥ 1 khía cạnh | 75,6% | 70,6% |
| Review có ≥ 1 khía cạnh mang cảm xúc | 63,8% | 57,9% |
| Sản phẩm thưa có hồ sơ | 77,5% | 71,2% |
| Người dùng có hồ sơ | 95,7% | 94,8% |
| Cặp đúng trong val (SP thưa) có S_Aspect ≠ 0 | 69,8% | 62,8% |

Tần suất khía cạnh (có "case"): Compatibility/Fit 41,5% review (bỏ "case" còn 22,7%), Design 27,9%, Durability 19,9%, Battery 19,8%, Price 16,3%, Display 14,1%, Camera 9,7%, Performance 7,8%. Cảm xúc lệch dương mạnh, đúng với 67% đánh giá 5 sao.

**Khả năng phân biệt của S_Aspect** (cặp đúng trong val so với một sản phẩm ngẫu nhiên cùng nhóm; từ điển có "case"):

| Nhóm | AUC S_Aspect | AUC prior chất lượng (không cá nhân hóa) |
| --- | --- | --- |
| Thưa | 0,645 | **0,668** |
| Dày | 0,625 | 0,631 |

## 3. Đề xuất sửa trong file đề xuất

1. **Mục 3.2, bước 2 — cắt dữ liệu tại 31/3/2023.** Sau tháng 3/2023 dữ liệu bị thu thập thiếu, nên nếu chia 80/10/10 theo phân vị thì tập test kéo dài 6 tháng với phân bố khác hẳn tập val. Cửa sổ mới là 1/10/2021 → 31/3/2023, vẫn đủ 18 tháng.
2. **Mục 3.2, bước 4 — bỏ lấy mẫu, dùng toàn bộ người dùng.** 328k tương tác vẫn nhỏ với RecBole/LightGCN. Lấy mẫu người dùng tạo ra "sản phẩm thưa giả": ở cấu hình A, 14,8% sản phẩm bị xếp vào nhóm thưa thực ra có hơn 50 tương tác. Lấy mẫu còn làm \|U_thưa\| giảm gần 3 lần. Đổi [GĐ] ở mục 3.2 thành [CHỐT] với số liệu ở mục 2.2.
3. **Mục 3.4 và 13 — nhóm "chưa xuất hiện" lớn hơn nhóm thưa** (33% so với 23% tương tác test). Cần nêu rõ trong báo cáo rằng ⅓ số đáp án đúng không mô hình nào trả về được, nên Recall toàn bộ bị chặn trên ở khoảng 0,67.
4. **Mục 8 và 10 — metric nhóm thưa sẽ rất nhỏ.** Popularity đạt NDCG@10 = 0,004 trên toàn bộ và đúng 0 trên nhóm thưa. Phải xếp hạng giữa 83k sản phẩm, trong đó 86% thuộc nhóm thưa, nên rất ít sản phẩm thưa lọt vào top-10. Khi đó ΔNDCG@10 giữa E và A có thể chỉ dựa vào vài chục lượt trúng, và khoảng tin cậy bootstrap dễ chứa 0. Nên:
   - thêm **Recall@50/100** và **thứ hạng trung vị (hoặc MRR) của sản phẩm đúng** cho nhóm thưa, làm chỉ số phụ nhạy hơn và cũng bootstrap;
   - ghi rõ rằng H4 dựa trên NDCG@10 có rủi ro lớn về công suất thống kê.
5. **Mục 4.2–4.3 — sửa từ điển khía cạnh trước khi gán gold:**
   - **bỏ "case"** khỏi Compatibility/Fit: từ này chiếm 17,8% lượt khớp nhưng thường chỉ chính sản phẩm (ốp lưng); chỉ giữ "fit/fits/compatible/port/cable/connect", hoặc khớp cụm "case fits";
   - "power" khớp nhầm vào tên máy ("moto g power"), "fast" khớp nhầm vào "fast shipping": cần luật bỏ mệnh đề nói về giao hàng hoặc người bán (shipping, delivery, seller, arrived);
   - **từ khóa vốn là từ cảm xúc** (durable, sturdy, cheap, expensive, fast, slow, broke, cracked, lag) phải tự mang cảm xúc; hiện các câu như "durable" hay "doesn't feel or look cheap" bị chấm 0;
   - cửa sổ phủ định 3 từ bỏ sót các câu như "didn't have a halfway decent …"; cân nhắc mở rộng đến hết mệnh đề;
   - soi tay 25 ví dụ ngẫu nhiên: khoảng ½ đúng cả khía cạnh lẫn cảm xúc. Mục tiêu F1 ≥ 0,6 khả thi nhưng chỉ sau khi sửa các điểm trên trên tập dev.
6. **Mục 5 và 7.3 — thêm cấu hình D′ = LightGCN + prior chất lượng không cá nhân hóa** (ví dụ trung bình s_i(a) qua các khía cạnh). Prior này phân biệt tốt hơn S_Aspect (AUC 0,668 so với 0,645). Nếu D′ ngang D thì phần "khớp sở thích" không đóng góp gì, và RQ3 phải trả lời thật bằng so sánh D và D′. Ngoài ra, với k = 3, giá trị trung bình của max\|s_i(a)\| ở sản phẩm thưa chỉ là 0,186 so với 0,489 ở sản phẩm dày. Vì vậy khi xếp hạng chung, S_Aspect **đẩy sản phẩm dày lên**, đi ngược mục tiêu. Nên thử k nhỏ hơn (1), hoặc báo cáo hiện tượng này.

Thêm hai điểm nhỏ:

- **Mục 4.4:** bộ Hu & Liu Nokia 6610 chỉ có 40 review và 338 nhãn (252 dương, 86 âm), với 111 khía cạnh khác nhau. Các nhãn phổ biến như phone, speakerphone, radio, reception, sound quality, ringtone và nhà mạng không thuộc 8 khía cạnh, và có 29 nhãn là khía cạnh ẩn. Ánh xạ nhãn mất khoảng 1 giờ, không đến nửa ngày. Đây là ứng viên đầu tiên trong "đường cắt nếu trễ".
- **Taxonomy:** cân nhắc thêm *Audio/Sound* nếu muốn dùng gold Hu & Liu; với danh mục chủ yếu là phụ kiện thì 8 khía cạnh hiện tại là đủ.

## 4. Lưu ý môi trường (máy đã chạy kiểm tra)

- Windows Application Control **chặn DLL Parquet và Feather của pyarrow** và chặn `pip.exe`, nên các script hiện ghi file trung gian bằng **pickle** (`.pkl`). Có thể RecBole/PyTorch cũng bị chặn tương tự: nên chạy huấn luyện trên **Colab hoặc Kaggle**, hoặc kiểm tra `import torch` ngay ngày 1.
- Tải từ máy chủ UCSD rất chậm (~0,13 MB/s); bản trên Hugging Face nhanh hơn khoảng 40 lần (~6 MB/s, file JSONL 9,3 GB). Script tải bản Hugging Face và nén gzip ngay khi tải (còn 2,9 GB).

## 5. Tái lập

```bash
# 1. Tải (Git Bash)
curl -L https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Cell_Phones_and_Accessories.jsonl | gzip -1 > data/raw/Cell_Phones_and_Accessories.jsonl.gz
# 2. Bảng tương tác (~6,5 phút)
python scripts/01_extract_interactions.py data/raw/Cell_Phones_and_Accessories.jsonl.gz data/interim/interactions_all.pkl
# 3. Tiền xử lý + chia thời gian, cấu hình C
python scripts/02_preprocess_split.py data/interim/interactions_all.pkl data/w18_all_end0331 --window-months 18 --min-user 5 --n-users 999999 --end-date 2023-04-01
# 4. Lấy text review cho mẫu (~6 phút)
python scripts/03_extract_texts.py data/raw/Cell_Phones_and_Accessories.jsonl.gz data/w18_all_end0331
# 5. Độ phủ khía cạnh (thêm --no-case để bỏ từ khóa "case"), tín hiệu S_Aspect, Popularity
python scripts/04_aspect_coverage.py data/w18_all_end0331 data/raw/lexicon/opinion-lexicon-English --no-case
python scripts/06_aspect_signal_test.py data/w18_all_end0331 data/raw/lexicon/opinion-lexicon-English
python scripts/05_popularity_sanity.py data/w18_all_end0331
```

Kết quả đã có sẵn: `data/w18_all_end0331/interactions_{train,val,test}.pkl` (cột: user_id, parent_asin, rating, timestamp, helpful_vote, verified, text_words, split, item_cnt_train, item_cnt_full_window), `reviews_sample.pkl` (có title và text), `stats.json`. Hai cấu hình còn lại nằm ở `data/w18_u5` (A) và `data/w18_all` (B).
