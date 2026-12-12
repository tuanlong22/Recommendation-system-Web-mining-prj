# Đề xuất bài tập lớn: Gợi ý sản phẩm theo khía cạnh cho sản phẩm thưa tương tác

**Tên tiếng Anh:** Aspect-aware Hybrid Recommendation for Sparse E-commerce Items
**Môn học:** Khai phá web (Web Mining) — Capstone project
**Chủ đề môn áp dụng:** Recommendation Systems, Opinion Mining, Link Analysis
**Thời gian:** 2 tuần (14 ngày)
**Dữ liệu:** Amazon Reviews 2023 — danh mục Cell Phones and Accessories, cửa sổ 1/10/2021 → 31/3/2023
**Nhóm:** 4 người
**Phiên bản:** 3.3.
- Bản 2 (10/12/2026): cập nhật sau khi kiểm tra dữ liệu thật; chi tiết ở `BAO_CAO_KHA_THI_DU_LIEU.md`.
- Bản 2.1 (11/12/2026): sửa luật Opinion Mining và cập nhật số liệu chạy trên toàn bộ review train (`scripts/07`).
- Bản 2.2 (11/12/2026): thêm 3 khía cạnh (Lắp đặt, Bảo vệ, Độ bám / giữ), tạo tập gold 100 review, chấm thử trên bộ nhãn Hu & Liu.
- Bản 2.3 (11/12/2026): nhóm đã gán xong tập gold; sửa 4 nhóm luật theo lỗi trên tập dev (luật v2.3) và chạy lại trên toàn bộ review train.
- Bản 3.0 (11/12/2026): gán 350 cụm ứng viên; chốt luật Opinion Mining v3 sau khi giữ các cụm không làm F1 dev giảm; chạy lại trên toàn bộ review train và chấm test một lần.
- Bản 3.1 (11/12/2026): tự cài BPR-MF và LightGCN bằng PyTorch thay cho RecBole; thêm bộ chấm chung cho mọi cấu hình; notebook Colab cho Bước 2.
- Bản 3.2 (11/12/2026): cài PPR, lưới gộp điểm A–E và D′, chạy test, bootstrap, xuất demo; gom thành một notebook chạy trên Colab/Kaggle.

Danh sách thay đổi ở Phụ lục B.

Ký hiệu trạng thái: **[CHỐT]** đã xác nhận · **[KN]** khuyến nghị, cần nhóm đồng ý · **[GĐ]** giả định, cần kiểm tra khi có dữ liệu · **[MỞ]** câu hỏi mở.

---

## 1. Tóm tắt

Hệ gợi ý dựa trên tương tác (collaborative filtering) xếp hạng kém với sản phẩm chỉ có vài lượt mua, vì không đủ tín hiệu hành vi để học. Review lại chứa thông tin mà lượt mua không có: người dùng quan tâm điều gì (pin, camera, độ bền), và sản phẩm được khen hay chê ở điểm nào.

Đề tài xây một hệ gợi ý lai gồm ba thành phần, mỗi thành phần ứng với một chủ đề môn học:

| Thành phần | Chủ đề môn | Vai trò |
| --- | --- | --- |
| LightGCN | Recommendation Systems | Học sở thích từ lịch sử tương tác |
| Khai phá ý kiến theo khía cạnh dựa trên từ điển (Hu & Liu) | Opinion Mining | Trích (khía cạnh, cảm xúc, câu bằng chứng) từ review, dựng hồ sơ người dùng và sản phẩm |
| Personalized PageRank trên đồ thị Người dùng–Sản phẩm–Khía cạnh | Link Analysis | Lan truyền mức liên quan qua đồ thị, tạo đường đi để giải thích |

Câu hỏi trung tâm: **tín hiệu ý kiến và tín hiệu đồ thị có giúp xếp hạng tốt hơn cho sản phẩm có 1–5 tương tác trong tập train không, so với chỉ dùng LightGCN? Và phần giúp được đến từ việc khớp sở thích cá nhân, hay chỉ từ việc biết sản phẩm nào được khen nhiều?**

**Quyết định thiết kế quan trọng [KN]:**

- Chỉ có hai mô hình phải huấn luyện là BPR-MF và LightGCN. Cả hai được viết gọn bằng PyTorch (`aspectrec/cf.py`, khoảng 150 dòng) và chạy trên Colab.
- Opinion Mining dùng phương pháp từ điển, không dùng LLM và không fine-tune, nên chạy được trên toàn bộ review bằng CPU trong vài phút.
- PPR và điểm khớp khía cạnh là thuật toán, không cần huấn luyện.
- Có thêm một cấu hình đối chứng dùng điểm chất lượng không cá nhân hóa (D′, mục 7.3). Kiểm tra dữ liệu cho thấy riêng điểm này đã phân biệt sản phẩm đúng tốt ngang S_Aspect.

**Tình trạng dữ liệu [CHỐT]:** dữ liệu đã được tải, làm sạch và chia sẵn trong `data/w18_all_end0331/` bằng các script `scripts/01–06`. Nhóm bắt đầu từ ngày 1 với dữ liệu thật. Opinion Mining (luật v2.1, chưa mở rộng từ điển ở Bước 2) đã chạy trên toàn bộ review train bằng `scripts/07`; kết quả nằm trong `data/w18_all_end0331/opinion/`.

---

## 2. Bài toán

### 2.1. Phát biểu

**Top-K recommendation chia theo thời gian.** Đầu vào là tập tương tác (người dùng, sản phẩm, rating, review, thời điểm) xảy ra trước mốc t_val. Với mỗi người dùng có tương tác trong giai đoạn test, hệ thống xếp hạng toàn bộ sản phẩm đã xuất hiện trong train và trả về top-K (K = 10, 20). Sản phẩm người dùng thực sự tương tác trong giai đoạn test được coi là liên quan.

| | Đầu vào | Đầu ra |
| --- | --- | --- |
| Hệ thống | ID người dùng | Top-10 sản phẩm, mỗi sản phẩm kèm điểm từng thành phần, khía cạnh được dùng để giải thích và câu trích từ review thật |
| Thực nghiệm | Dữ liệu đã chia train/validation/test | Bảng metric theo mô hình và theo nhóm độ thưa của sản phẩm, bảng ablation, bảng chất lượng Opinion Mining |

### 2.2. Câu hỏi nghiên cứu

- **RQ1:** Các baseline CF (Popularity, BPR-MF, LightGCN) hoạt động thế nào trên sản phẩm thưa so với sản phẩm dày?
- **RQ2:** Thêm Personalized PageRank trên đồ thị dị thể có cải thiện xếp hạng không, và cải thiện ở nhóm sản phẩm nào?
- **RQ3:** Tín hiệu khía cạnh trích bằng từ điển có mang thêm thông tin ngoài CF và đồ thị không? **Phần thông tin đó là cá nhân hóa (khớp khía cạnh người dùng quan tâm) hay chỉ là chất lượng chung của sản phẩm?**
- **RQ4:** Phương pháp từ điển trích khía cạnh và cảm xúc chính xác đến đâu, và lỗi thường gặp là gì?

---

## 3. Dữ liệu và tiền xử lý

### 3.1. Nguồn dữ liệu

| Nguồn | Dùng cho | Ghi chú |
| --- | --- | --- |
| Amazon Reviews 2023, Cell_Phones_and_Accessories, file review | Tương tác, review, timestamp | 20.812.945 review. Trường: user_id, parent_asin, rating, title, text, timestamp, helpful_vote, verified_purchase. **Tải từ Hugging Face** (`McAuley-Lab/Amazon-Reviews-2023`, ~6 MB/s); máy chủ UCSD chỉ ~0,13 MB/s |
| Amazon Reviews 2023, Cell_Phones_and_Accessories, file meta | Tên sản phẩm cho demo | Chỉ dùng title và ảnh để hiển thị, không dùng làm đặc trưng |
| Opinion Lexicon của Hu & Liu (2004) | Xác định cảm xúc | 6.789 từ (2.006 dương, 4.783 âm) |
| Bộ review gán nhãn của Hu & Liu, file Nokia 6610 | Tập gold phụ cho Opinion Mining | 40 review, 338 nhãn dạng `feature[+2]`, 111 feature khác nhau, 29 nhãn ẩn. Phần lớn nhãn nằm ngoài taxonomy (mục 4.4) |

### 3.2. Các bước tiền xử lý [CHỐT]

1. **Làm sạch:** bỏ bản ghi thiếu user_id, parent_asin hoặc timestamp (thực tế không có bản ghi nào thiếu). Với mỗi cặp (người dùng, sản phẩm) chỉ giữ lần tương tác sớm nhất: 20,81M → 20,56M cặp. Dùng `parent_asin` làm ID sản phẩm để gộp các biến thể màu và dung lượng.
2. **Cắt cửa sổ thời gian: 1/10/2021 → 31/3/2023 (18 tháng).** Dữ liệu sau tháng 3/2023 bị thu thập thiếu. Mỗi tháng có khoảng 190–230k tương tác cho đến 3/2023, sau đó tụt còn 132k (4/2023), 77k, 50k, 42k, 28k và 1,9k (9/2023). Nếu giữ phần đuôi này, tập test sẽ kéo dài 6 tháng với phân bố khác hẳn tập validation.
3. **Lọc phía người dùng:** giữ người dùng có ít nhất 5 tương tác trong cửa sổ. **Không lọc phía sản phẩm.** Lọc 5-core cả hai phía sẽ xóa đúng nhóm sản phẩm thưa cần nghiên cứu.
4. **Không lấy mẫu người dùng.** Dùng toàn bộ 42.939 người dùng đủ điều kiện. Có hai lý do:
   - 328k tương tác vẫn nhỏ, huấn luyện LightGCN trên GPU của Colab là đủ.
   - Lấy mẫu làm sai nhóm độ thưa. Khi lấy 15.000 người, 14,8% sản phẩm bị xếp vào nhóm "thưa" thực ra có hơn 50 tương tác trên toàn bộ dữ liệu (không lấy mẫu thì còn 5,9%). Số người dùng của nhóm thưa trong tập test cũng giảm gần 3 lần.
5. **Kết quả kiểm tra dữ liệu:**

| Chỉ số | Giá trị |
| --- | --- |
| Người dùng / sản phẩm / tương tác | 42.939 / 87.521 / 327.916 |
| Mật độ | 8,7 × 10⁻⁵ |
| Tương tác mỗi người dùng | trung vị 6, p90 = 12, p99 = 30 |
| Sản phẩm chỉ có 1 tương tác | 57,8% |
| Số từ mỗi review | trung vị 30, p90 = 126; 14% review có ≤ 5 từ |
| Phân bố rating | 66,9% 5 sao, 6,9% 1 sao; 67,1% là verified purchase |

Bảng số người dùng có ≥ 5 tương tác theo độ dài cửa sổ (12, 18, 24, 36 tháng) có trong báo cáo khả thi, nếu nhóm muốn mở rộng.

### 3.3. Chia theo thời gian [CHỐT]

Sắp xếp toàn bộ tương tác theo timestamp và lấy hai mốc phân vị:

| Tập | Khoảng thời gian | Số tương tác | Dùng để |
| --- | --- | --- | --- |
| **Train** | trước 21/1/2023 | 262.332 (80%) | Huấn luyện, dựng hồ sơ và đồ thị |
| **Validation** | 21/1 → 27/2/2023 | 32.792 (10%) | Chọn siêu tham số và trọng số gộp |
| **Test** | 27/2 → 31/3/2023 | 32.792 (10%) | Chỉ chạy một lần khi đã chốt cấu hình |

Khi đánh giá trên test, mô hình được huấn luyện lại trên train + validation **[KN]**. Hồ sơ khía cạnh, đồ thị và nhóm độ thưa cũng được dựng lại trên train + validation.

**Người dùng được đánh giá:** chỉ những người có ít nhất 1 tương tác trước mốc chia: 12.036 người ở validation, 11.650 người ở test. Người dùng hoàn toàn mới (764 người ở validation, 551 ở test) không thuộc phạm vi đề tài, chỉ báo cáo số lượng.

### 3.4. Nhóm độ thưa của sản phẩm

Đếm số tương tác của mỗi sản phẩm **chỉ trong dữ liệu học** (train khi đánh giá trên validation, train + validation khi đánh giá trên test):

| Nhóm | Định nghĩa | Vai trò trong báo cáo | Tương tác test, \|U_g\| |
| --- | --- | --- | --- |
| Thưa | 1–5 tương tác | **Nhóm đánh giá chính** | 6.590 (22,6%), 4.718 người dùng |
| Dày | > 5 tương tác | Đối chứng | 13.003 (44,5%), 7.388 người dùng |
| Chưa xuất hiện | 0 tương tác | Chỉ báo cáo số lượng | 9.619 (32,9%), 5.544 người dùng |

Trong dữ liệu học của test có 83.021 sản phẩm, trong đó 85,9% thuộc nhóm thưa. **Nhóm "chưa xuất hiện" lớn hơn nhóm thưa:** khoảng ⅓ đáp án đúng nằm ngoài khả năng của mọi thành phần, nên Recall trên toàn bộ bị chặn trên ở khoảng 0,67. Đây là giới hạn của đề tài, không phải kết quả. Báo cáo phải ghi rõ điều này.

Nếu cần thêm mẫu, nới nhóm thưa thành 1–10 tương tác: 10.086 tương tác test, 6.381 người dùng.

### 3.5. Quy tắc chống rò rỉ dữ liệu

- Hồ sơ khía cạnh, đồ thị, độ phổ biến và các nhóm độ thưa chỉ dùng dữ liệu trước mốc chia.
- Review của tương tác trong validation và test không được dùng ở bất kỳ đâu, vì bản thân việc có review đã cho biết người dùng mua sản phẩm đó.
- Trọng số gộp chọn trên validation, không chọn trên test.
- Có test tự động kiểm tra: mọi timestamp dùng để dựng đặc trưng phải nhỏ hơn mốc chia.
- Cột `item_cnt_full_window` trong file đã chia (đếm trên toàn bộ người dùng) **chỉ dùng để phân tích**, không được dùng làm đặc trưng.

---

## 4. Opinion Mining: trích khía cạnh dựa trên từ điển

Phần này đi theo hướng khai phá ý kiến dựa trên đặc trưng của Hu & Liu (2004). Bước gán cảm xúc dùng cách tính theo khoảng cách từ của Ding, Liu & Yu (2008).

### 4.1. Đầu ra

Với mỗi review, trả về danh sách bộ ba:

```json
{
  "review_id": "R001",
  "opinions": [
    {"aspect": "battery", "polarity": "positive", "score": 1.5,
     "evidence": "The battery easily lasts two days."},
    {"aspect": "camera", "polarity": "negative", "score": -1.0,
     "evidence": "but the camera is not great in low light."}
  ]
}
```

Review không nhắc khía cạnh nào thì trả danh sách rỗng. **Không nhắc khác với trung tính:** chỉ ghi "neutral" khi có nhắc khía cạnh mà không có từ cảm xúc. Cảm xúc chỉ dựa vào nội dung, không suy ra từ số sao.

### 4.2. Taxonomy khía cạnh [KN]

11 khía cạnh, phù hợp với cả điện thoại lẫn phụ kiện: 8 khía cạnh gốc và 3 khía cạnh thêm ở bản 2.2. Từ khóa đã sửa theo kết quả chạy trên 262k review train. Hai cột cuối là kết quả chạy luật v2.3, tức chưa mở rộng từ điển ở Bước 2:

| Khía cạnh | Từ khóa gốc | % review nhắc (v2.3) | Dương / âm / trung tính |
| --- | --- | --- | --- |
| Battery | battery, battery life, charge, charging, lasts, mah, power bank | 18,8% | 60% / 12% / 28% |
| Camera | camera, photo, picture, lens, video, selfie | 8,7% | 42% / 13% / 46% |
| Display | screen, display, brightness, resolution, touch | 10,1% | 48% / 19% / 33% |
| Performance | speed, fast, slow, lag, performance, processor, app | 4,1% | 61% / 19% / 20% |
| Price / Value | price, priced, value, money, cost, cheap, worth, expensive | 15,9% | 59% / 20% / 21% |
| Design | design, look, color, size, weight, feel, slim | 27,9% | 68% / 10% / 22% |
| Durability | durable, sturdy, quality, broke, cracked, scratch, lasted | 21,2% | 69% / 20% / 11% |
| Compatibility / Fit | fit, fits, compatible, port, cable, connect | 22,7% | 69% / 12% / 19% |
| **Installation** (Lắp đặt, mới) | install(ed/ation/ing), apply, applied, bubble, align(ment), instructions, set up, setup | 10,7% | 64% / 17% / 20% |
| **Protection** (Bảo vệ, mới) | protect(s/ed), protection, protective, drop, dropped, shockproof | 14,3% | 57% / 12% / 31% |
| **Grip / Hold** (Độ bám / giữ, mới) | grip, magnet, magnetic, suction, adhesive, hold, holds | 14,2% | 66% / 15% / 19% |

Các thay đổi so với bản 1:

- **Bỏ "case"** khỏi Compatibility/Fit. Từ này chiếm 17,8% tổng lượt khớp, nhưng trong danh mục này nó thường chỉ chính sản phẩm (ốp lưng), không phải một khía cạnh. Giữ cụm "case fits" nếu cần.
- **Thêm 3 khía cạnh** (bản 2.2). Các cụm này nổi lên trong danh sách cụm danh từ phổ biến (mục 4.3, Bước 2), vì danh mục có nhiều ốp lưng, miếng dán và giá đỡ:
  - Tần suất trên review train: Lắp đặt 12,2%, Bảo vệ 13,9%, Độ bám / giữ 18,5%.
  - Không thêm Âm thanh (1,8%) và Độ thoải mái (6,6%, chủ yếu dây đồng hồ và tai nghe).
  - Cụm "mount" không dùng làm từ khóa, vì đó là tên sản phẩm (giá đỡ), giống "case".
  - Phép thử bỏ từng khía cạnh nằm ở mục 5.4.
- **Bỏ qua các cụm "screen protector", "camera protector", "lens protector"** (v2.1). Lý do giống "case": đây là tên sản phẩm, nhưng trước khi sửa chúng bị tính vào Display. 6,7% review train nhắc tới "screen protector". Sau khi bỏ, tỷ lệ review nhắc Display giảm từ 14,1% xuống 10,1%.
- **Bỏ "power" đứng một mình**, vì nó khớp nhầm vào tên máy ("moto g power") và nút nguồn. Thay bằng cụm "power bank".
- **"fast", "slow" đứng cạnh charge/charging** được gán vào Battery, không gán vào Performance.

Không dùng khía cạnh "Other" khi dựng hồ sơ, vì nó không mang tín hiệu sở thích.

### 4.3. Các bước xử lý

**Bước 1 — Tiền xử lý văn bản.** Ghép title + text của review, bỏ HTML (`<br />` đổi thành xuống dòng, giải mã các ký tự dạng `&#34;`), tách câu, chuyển chữ thường và tách từ. Mỗi câu lại được tách thành mệnh đề tại các từ nối đối lập ("but", "however", "although", "though"). Làm vậy để câu "pin tốt nhưng camera tệ" không bị trộn cảm xúc giữa hai khía cạnh.
- **Bản đang chạy** (`aspectrec/opinion.py`): tách từ bằng regex, lemma đơn giản (bỏ đuôi số nhiều). Chạy 262k review mất khoảng 50 giây trên 10 tiến trình CPU.
- **Tùy chọn:** spaCy (`en_core_web_sm`) để lấy lemma và nhãn từ loại chuẩn hơn. Máy kiểm tra dữ liệu không cài được spaCy, nên phần này chạy trên Colab nếu dùng; chỉ cần thay hàm `tokenize` và `lemma`.

**Bước 2 — Mở rộng từ điển khía cạnh theo kiểu Hu & Liu (frequent features).**
1. Đếm tần suất các danh từ và cụm danh từ trong review train. Vì không có bộ gắn nhãn từ loại, bản hiện tại lấy "danh từ" theo mẫu: 1–2 từ đứng sau từ hạn định (the, this, my…), bỏ từ dừng và từ cảm xúc.
2. Lấy khoảng 300 cụm phổ biến nhất. Một người gán tay mỗi cụm vào một trong 11 khía cạnh hoặc bỏ qua (khoảng 2–3 giờ). **Danh sách đã sẵn:** `data/w18_all_end0331/opinion/feature_candidates.csv` (300 cụm mới và 50 cụm có chứa từ khóa cũ, mở được bằng Excel, điền vào cột `aspect`). Đầu danh sách chủ yếu là tên sản phẩm (phone, case, watch, charger), những cụm này đánh dấu bỏ qua. Các cụm đáng chú ý: magnet, magnetic, magsafe, suction, plastic, material, adhesive, glass, edges, buttons, fingerprint reader, kickstand, installation, instructions.
   **[MỞ]** "installation", "instructions" và lỗi bọt khí xuất hiện nhiều vì danh mục có nhiều miếng dán màn hình. Nhóm cần quyết định có thêm khía cạnh *Dễ lắp đặt* hay gộp vào khía cạnh có sẵn.
3. Gộp với từ khóa gốc thành từ điển khía cạnh cuối cùng. Ghi lại phiên bản để tái lập.

**Bước 3 — Phát hiện khía cạnh.** Trong mỗi mệnh đề, khớp từ điển khía cạnh (khớp theo lemma, ưu tiên cụm dài như "battery life" trước "battery"). Mỗi lần khớp là một lần nhắc khía cạnh.
- **Bỏ mệnh đề nói về giao hàng hoặc người bán** (có các từ shipping, delivery, shipped, arrived, seller, package). Nếu không bỏ, "fast shipping" sẽ bị tính vào Performance. Khoảng 3,5% review có ít nhất một mệnh đề bị bỏ.
- **Bỏ qua cụm là tên sản phẩm** (v2.1): "screen protector", "camera protector", "lens protector", kể cả dạng số nhiều. Từ "screen" đứng riêng ở chỗ khác trong mệnh đề vẫn được tính.
- **"cheap" nói về chất lượng** (v2.1): nếu "cheap" đứng sau look/feel/made/plastic… hoặc trước plastic/material, thì gán vào Durability thay vì Price. Ví dụ "Looks cheap", "Cheap plastic".

**Bước 4 — Gán cảm xúc cho từng lần nhắc.**
- Tìm từ cảm xúc trong Opinion Lexicon nằm cùng mệnh đề, trong cửa sổ ±5 từ quanh từ khía cạnh.
- **Từ khóa tự mang cảm xúc:** nếu bản thân từ khía cạnh là từ cảm xúc (durable, sturdy, cheap, expensive, fast, slow, lag, broke, cracked), tính luôn cảm xúc của nó với khoảng cách 1. Bản chạy thử chấm 0 cho các câu như "durable" hay "doesn't feel or look cheap".
- **Phủ định:** nếu một trong các từ "not, no, never, n't, hardly, barely, without" (kể cả dạng viết thiếu dấu "dont", "doesnt", "cant") đứng trước từ cảm xúc **trong cùng mệnh đề và cách tối đa 4 từ** thì đảo dấu. Cửa sổ 3 từ của bản 1 bỏ sót các câu như "didn't have a halfway decent design".
- **Điểm theo khoảng cách** (Ding, Liu & Yu 2008): điểm = tổng các (±1 / khoảng cách từ). Điểm > 0 là positive, < 0 là negative, = 0 (có nhắc nhưng không có từ cảm xúc) là neutral.
- **Bổ sung từ điển theo miền [KN]:** thêm khoảng 30–50 từ mà từ điển chung bỏ sót, như "lasts", "drains", "died", "cracked", "loose", "snug", "survived". Ghi riêng thành file để báo cáo.
- **Từ phụ thuộc ngữ cảnh:** một số luật nhỏ, ví dụ "long" + battery là dương, "long" + charging là âm; "quick/quickly" + charge là dương. Mẫu kỳ vọng không đạt, như "expected faster charging", vẫn bị chấm sai thành dương; chưa thêm luật cho mẫu này. Từ giờ chỉ thêm luật sau khi phân tích lỗi trên tập dev.
- **Luật bổ sung v2.1**, rút ra khi soi tay 60 ví dụ ngẫu nhiên:
  - "fit/fits" dùng như **động từ** thì tự mang cảm xúc dương: "fits my phone" là dương, "doesn't fit" là âm. Dùng như **danh từ** ("great fit", "the fit is loose") thì không cộng thêm.
  - "like" là giới từ ("looks like") hoặc trong cụm "like to" thì không tính là từ khen.
  - "easy/easily/quickly/fast" đứng ngay sau từ hư hỏng (broke, scratches, cracks…) là nhấn mạnh tiêu cực: "broke easily" là âm.
- **Luật cho 3 khía cạnh mới** (v2.2):
  - "protects" và "holds" dùng như động từ thì tự mang cảm xúc dương, giống "fits": "doesn't hold my phone" là âm.
  - "bubble(s)" tự mang cảm xúc âm: "no bubbles" là dương.
- **Luật v2.3**, sửa theo lỗi trên tập dev (mục 4.4); chỉ thêm luật mang tính tổng quát, không viết luật riêng cho từng câu:
  - Động từ đứng sau "to" không tự mang cảm xúc: "allow the camera to fit", "designed to fit", "I get these to protect my screen" là trung tính. Trước đó "to fit" cộng +1 và triệt tiêu "Does not fit" trong cùng review.
  - Bỏ "package" khỏi bộ lọc giao hàng: phần lớn mệnh đề có "package" nói về đồ đi kèm ("the package comes with instructions"), không phải giao hàng. Mệnh đề có arrived, shipping, delivery, seller… vẫn bị lọc.
  - Luật ngữ cảnh high/low: "high quality" là dương, "low quality" là âm, "low price(d)" là dương, "high price" là âm; chỉ tính khi cách từ khóa tối đa 3 từ. Thêm "priced" vào từ khóa Giá.
  - Bỏ qua các cụm chỉ bộ phận ốp lưng và ảnh minh họa: "camera hole/cutout/visor/bump", "attached photo", "true to the picture", "in the picture".

**Bước 5 — Gộp ở mức review.** Nếu một khía cạnh được nhắc nhiều lần trong cùng review, cộng điểm lại. Câu bằng chứng là câu có trị tuyệt đối điểm lớn nhất.

**Bước 6 — Chạy trên toàn bộ review train.** Ghi ra `review_aspects` với các cột review_id, user_id, item_id, timestamp, aspect, polarity, score, n_mentions, evidence. **Đã chạy:** `python scripts/07_opinion_mining.py data/w18_all_end0331` cho 442.489 dòng từ 197.718 review (luật v2.3). Kết quả lưu dạng `.pkl` vì máy chặn thư viện ghi parquet; Colab ghi được parquet.

**Kết quả chạy trên review train (chưa qua Bước 2):**

| Phiên bản | Review có ≥ 1 khía cạnh | Review có khía cạnh mang cảm xúc |
| --- | --- | --- |
| Regex trước đó (8 khía cạnh) | 70,6% | 57,9% |
| v2.1 (8 khía cạnh) | 68,9% | 60,2% |
| v2.2 (11 khía cạnh) | 75,4% | 67,7% |
| **v2.3 (11 khía cạnh, sửa theo dev)** | **75,4%** | **67,6%** |

Bản v2.1 giảm so với regex chủ yếu vì đã bỏ "screen protector". Bản v2.2 tăng lại nhờ 3 khía cạnh mới. Bản v2.3 gần như giữ nguyên độ phủ; thay đổi chủ yếu ở chiều cảm xúc và ở khía cạnh Camera (giảm từ 9,5% xuống 8,7% review).

Soi tay 60 ví dụ ngẫu nhiên của bản v2 (một người chấm, chấm lỏng tay) thì khoảng 60% đúng cả khía cạnh lẫn cảm xúc. Khi chấm lại đúng 60 ví dụ đó bằng luật v2.1, khoảng 75% đúng. **Con số 75% chỉ để tham khảo:** luật v2.1 được viết ra từ chính 60 ví dụ này, nên đây là đánh giá trên dữ liệu đã dùng để sửa luật. Độ chính xác thật phải đo trên tập gold (mục 4.4).

Các lỗi còn lại chủ yếu là: nhắc khía cạnh của vật khác ("computer display", "camera bag"), câu giải thích chung chung, so sánh với sản phẩm khác, và kỳ vọng không đạt.

### 4.4. Đánh giá chất lượng Opinion Mining

| Tập gold | Kích thước | Dùng để |
| --- | --- | --- |
| **Review của nhóm, lấy từ train Amazon 2023 — tập chính** | 100 review: dev 30 + test 70; 2 người cùng gán 50 review | Đánh giá đúng trên dữ liệu của đề tài; tính Cohen's kappa |
| Review điện thoại Nokia 6610 của Hu & Liu — tập phụ | 40 review, 338 nhãn | Đối chiếu với dữ liệu có nhãn chuẩn. Ánh xạ nhãn mất khoảng 1 giờ. **Chỉ chấm trên các nhãn ánh xạ được** về 11 khía cạnh, và báo cáo tỷ lệ ánh xạ được. **Đã làm**, xem bên dưới |

**Tập gold của nhóm [CHỐT cách lấy mẫu]:** đã lấy mẫu bằng `scripts/08_make_gold.py`. Tập này dùng để sửa luật (dev) và để báo cáo (test); khác với 60 ví dụ soi tay ở mục 4.3, vốn là mẫu ngẫu nhiên dùng để phát hiện lỗi.
- **Lấy mẫu:** 20 review cho mỗi mức 1–5 sao, chỉ lấy review dài 10–150 từ. Mỗi mức sao chia 6 dev + 14 test, tổng dev 30, test 70.
- **Gán chung:** 50 review (3 dev + 7 test mỗi mức sao) để tính kappa.
- **Các file trong `gold/`:**
  - `nhan_A.xlsx` (100 review) và `nhan_B.xlsx` (50 review): file Excel có ô chọn sẵn +, -, 0.
  - `HUONG_DAN_GAN_NHAN.md`: định nghĩa 11 khía cạnh, ranh giới giữa các khía cạnh dễ nhầm, 10 quy tắc và ví dụ.
  - `gold_reviews.csv`: có số sao; người gán không mở file này.
- **Thời gian gán:** khoảng 75 phút cho người A, 40 phút cho người B.
- **Đã gán xong (11/12/2026):** người A 169 nhãn trên 93 review; người B 93 nhãn trên 49 review. Gần như mọi nhãn đều mang cảm xúc (chỉ 3 nhãn trung tính); Độ bền, Vừa vặn và Thiết kế nhiều nhất.
- **Độ đồng thuận giữa hai người gán** (50 review chung, 550 ô): kappa phát hiện **0,83**, kappa nhãn đầy đủ **0,82**, trùng 94,9%. Trong 28 ô bất đồng, 25 ô là một người gán còn người kia bỏ trống (B gán thêm 18, A gán thêm 7); chỉ 3 ô khác chiều cảm xúc. Mức kappa này đủ tốt để dùng nhãn của A làm gold.
- **Kết quả trên dev, trước và sau khi sửa luật theo dev:**

  | Chỉ số | v2.2 | v2.3 |
  | --- | --- | --- |
  | Phát hiện khía cạnh P / R / F1 | 0,65 / 0,62 / 0,64 | 0,71 / 0,65 / **0,68** |
  | Bộ (khía cạnh, cảm xúc) F1 | 0,37 | **0,43** |
  | Macro-F1 cảm xúc, 3 lớp | 0,46 | 0,49 |
  | Chỉ tính dự đoán có cảm xúc: phát hiện F1 / bộ F1 / macro-F1 cảm xúc | 0,53 / 0,44 / 0,83 | 0,58 / 0,51 / **0,88** |
  | Số lỗi (bỏ sót / thừa / sai cảm xúc) | 53 (21 / 18 / 14) | 47 (19 / 15 / 13) |
  | Luật v3: phát hiện khía cạnh P / R / F1 | — | 0,72 / 0,69 / **0,70** |
  | Luật v3: bộ (khía cạnh, cảm xúc) F1 | — | **0,46** |
  | Luật v3: macro-F1 cảm xúc, 3 lớp | — | 0,50 |

  - **Lưu ý:** luật v2.3 được sửa dựa trên chính tập dev, nên con số v2.3 trên dev là lạc quan. Con số dùng để báo cáo là trên tập test, chỉ chạy một lần khi chốt luật.
  - Điểm cảm xúc 3 lớp thấp vì máy trả về **trung tính** quá nhiều (16/51 dự đoán), trong khi gold gần như không có nhãn trung tính. Khi máy đã có từ cảm xúc thì thường đúng chiều (macro-F1 0,88).
  - Lỗi còn lại ở `gold/loi_dev.csv`. Khoảng 2/3 số lỗi bỏ sót là **khía cạnh ẩn** không có từ khóa ("prongs are too short", "buttons difficult to press", "strap is so tight"), là giới hạn của phương pháp từ điển. Lỗi sai cảm xúc chủ yếu là ý chê ngầm qua con số ("only gives me a 60% charge") và thiếu từ cảm xúc ("adhesive is not staying").

**Kết quả test một lần sau khi chốt luật v3 (70 review):** phát hiện khía cạnh P 0,61 / R 0,70 / F1 **0,65**; bộ (khía cạnh, cảm xúc) F1 **0,39**; macro-F1 cảm xúc 3 lớp **0,45**. Có 114 nhãn gold, 132 dự đoán; trong 80 khía cạnh phát hiện đúng, Cohen's kappa trên 35 review gán chung là 0,854 (phát hiện) và 0,840 (nhãn đầy đủ), đồng ý 95,8%. Test đã được xem; không sửa luật sau lần chạy này.

**Phân tích 118 lỗi trên test (`gold/loi_test.csv`):**

| Nhóm lỗi | Số lỗi |
| --- | ---: |
| Nhầm khía cạnh hoặc từ khóa chung/tên sản phẩm | 50 |
| Khía cạnh ẩn | 32 |
| Từ cảm xúc hoặc ngữ cảnh | 14 |
| Phủ định/phạm vi phủ định | 8 |
| Kỳ vọng không đạt | 5 |
| Khía cạnh của vật khác | 4 |
| So sánh | 4 |
| Mệnh đề giao hàng/người bán bị lọc | 1 |
| **Tổng** | **118** |

Các nhóm lớn nhất là nhầm khía cạnh/từ khóa chung và khía cạnh ẩn. Lỗi cảm xúc còn lại thường do từ mang ý kiến ngầm, từ đa nghĩa hoặc hai ý trái chiều trong cùng review. Các nhãn trong bảng là nguyên nhân chính được gán thủ công cho từng dòng lỗi.

**Kết quả trên Hu & Liu (Nokia 6610), luật v2.2 và v2.3 (hai bản cho cùng kết quả).** Cách làm: ánh xạ đặc trưng sang khía cạnh theo `resources/huliu_feature_map.csv` (111 đặc trưng), gộp ở mức review, chỉ so các khía cạnh mang cảm xúc. Chạy bằng `scripts/10_eval_huliu.py`.
- Ánh xạ được 113 trên 338 nhãn (33%), về 7 khía cạnh. Phần còn lại là âm thanh, nhà mạng, chức năng phần mềm và nhãn chung "phone".
- Phát hiện khía cạnh: P 0,61 / R 0,65 / F1 **0,63**.
- Bộ (khía cạnh, cảm xúc): F1 **0,59**.
- Macro-F1 cảm xúc (2 lớp) trên 44 khía cạnh phát hiện đúng: **0,87**.
- Theo khía cạnh: Pin (F1 0,96) và Màn hình (0,81) tốt. Độ bền chỉ có precision 0,21, vì "quality" trong review điện thoại thường là "sound quality" hoặc "call quality" — lỗi do khác miền, ít gặp với phụ kiện. Tương thích (0,18) và Camera (0,22) có rất ít nhãn (7 và 3).
- **Lưu ý:** tập này rất nhỏ (40 review, 68 khía cạnh có nhãn) và là review điện thoại năm 2004, nên chỉ dùng để đối chiếu, không thay được tập gold của nhóm.

Nhiều nhãn phổ biến trong bộ Hu & Liu không thuộc 11 khía cạnh: phone (54 nhãn), speakerphone, radio, reception, sound quality, ringtone và nhà mạng (t-mobile, sprint). **[MỞ]** Nếu muốn dùng nhiều hơn tập này thì thêm khía cạnh *Audio/Sound*; với danh mục chủ yếu là phụ kiện thì không cần.

Tập dev 30 review dùng để sửa từ điển và luật. **Tập test chỉ chạy một lần** sau khi chốt. Review gán nhãn được lấy mẫu phân tầng theo rating, để không bị lệch về review 5 sao.

Chỉ số:
- Phát hiện khía cạnh: Precision, Recall, F1 (mức review × khía cạnh).
- Bộ (khía cạnh, cảm xúc): Precision, Recall, F1.
- Cảm xúc trên các khía cạnh phát hiện đúng: macro-F1 trên 3 lớp.
- Độ phủ: tỷ lệ review có ít nhất một khía cạnh; tỷ lệ người dùng và sản phẩm có hồ sơ khía cạnh.

**Phân tích lỗi:** chọn 50 lỗi, chia theo loại: khía cạnh ẩn ("dies by noon" là nói về pin nhưng không có từ khóa), mỉa mai, so sánh với sản phẩm khác, từ phụ thuộc ngữ cảnh, kỳ vọng không đạt, lỗi phủ định, nhầm tên sản phẩm với khía cạnh ("g power", "case", "screen protector"), khía cạnh của vật khác ("computer display", "camera bag"), review nói về người bán thay vì sản phẩm.

**So sánh tùy chọn:** thay Bước 4 bằng một mô hình ABSA có sẵn trên Hugging Face và so trên cùng tập gold. Chỉ làm khi phần chính đã xong.

---

## 5. Hồ sơ khía cạnh và điểm khớp

### 5.1. Hồ sơ người dùng = mức quan tâm (không phải cảm xúc)

Người hay chê camera là người **quan tâm** camera. Vì vậy hồ sơ người dùng đo tần suất nhắc khía cạnh, không phân biệt khen hay chê:

```latex
w_u(a) = \frac{\text{tf}_u(a) \cdot \text{idf}(a)}{\sum_{a'} \text{tf}_u(a') \cdot \text{idf}(a')}, \quad \text{tf}_u(a) = \frac{\#\text{review của } u \text{ nhắc } a}{\#\text{review của } u}, \quad \text{idf}(a) = \log\frac{N_{\text{user}}}{\#\text{user nhắc } a}
```

Hệ số idf làm giảm trọng số của khía cạnh mà ai cũng nhắc (ví dụ Design và Compatibility/Fit), để khía cạnh đặc trưng của từng người nổi lên. Luật v2.3: 95,5% người dùng được đánh giá (có lịch sử train và có tương tác ở val) có hồ sơ.

### 5.2. Hồ sơ sản phẩm = cảm xúc có làm mượt

```latex
s_i(a) = \frac{n^{+}_i(a) - n^{-}_i(a)}{n^{+}_i(a) + n^{-}_i(a) + n^{0}_i(a) + k}, \quad k \in \{1, 3\}
```

Hằng số k kéo điểm của sản phẩm ít review về 0, để sản phẩm chỉ có 1 review khen không bị coi là hoàn hảo. Giá trị nằm trong khoảng (−1, 1).

**Tác dụng phụ của k:** với luật v2.3, giá trị trung bình của max\|s_i(a)\| như sau:

| k | Sản phẩm thưa | Sản phẩm dày | Tỷ lệ thưa / dày |
| --- | --- | --- | --- |
| 3 | 0,188 | 0,500 | 0,38 |
| 1 | 0,360 | 0,699 | 0,51 |

Với k = 3, khi xếp hạng chung S_Aspect có xu hướng **đẩy sản phẩm dày lên**, đi ngược mục tiêu của đề tài. k = 1 giảm bớt độ lệch này, còn AUC gần như không đổi (mục 5.4). **[KN]** Chọn k ∈ {1, 3} trên validation theo NDCG của nhóm thưa, và báo cáo hiện tượng này.

Luật v2.3: 75,2% sản phẩm thưa có hồ sơ, 68,8% có ít nhất một s_i(a) ≠ 0 (v2.1 với 8 khía cạnh: 69,8% và 62,8%). Ở sản phẩm dày, hai tỷ lệ này là 100% và 99,8%. File: `opinion/item_profile_k1.pkl`, `opinion/item_profile_k3.pkl`.

### 5.3. Điểm khớp khía cạnh

```latex
S_{\text{Aspect}}(u, i) = \sum_{a} w_u(a) \cdot s_i(a)
```

Sản phẩm được khen ở đúng khía cạnh người dùng quan tâm thì điểm cao; bị chê ở khía cạnh đó thì điểm âm.

**Thiếu hồ sơ:** nếu người dùng hoặc sản phẩm không có hồ sơ thì S_Aspect = 0 (trung tính), không coi là âm. Báo cáo tỷ lệ cặp bị thiếu, tách riêng cho nhóm thưa và nhóm dày. Luật v2.3, trên validation: trong các cặp đúng, S_Aspect ≠ 0 ở 67,8% cặp thuộc nhóm thưa và 90,7% cặp thuộc nhóm dày.

Tính cho mọi cặp bằng một phép nhân ma trận: W (người dùng × 11) nhân Sᵀ (11 × sản phẩm).

### 5.4. Điểm chất lượng không cá nhân hóa (đối chứng)

```latex
Q(i) = \frac{1}{|A|}\sum_{a \in A} s_i(a), \quad |A| = 11
```

Q(i) giống nhau cho mọi người dùng, chỉ cho biết sản phẩm được khen nhiều hay ít. Nó dùng cho cấu hình D′ ở mục 7.3.

**Vì sao cần đối chứng này:** trên validation, ghép mỗi cặp đúng với một sản phẩm ngẫu nhiên cùng nhóm rồi đo AUC (cùng mẫu âm cho mọi phiên bản):

| Phiên bản luật | Nhóm thưa: S_Aspect / Q(i) | Nhóm dày: S_Aspect / Q(i) |
| --- | --- | --- |
| Regex trước đó, k = 3 | 0,645 / **0,668** | 0,625 / 0,631 |
| v2.1, k = 3 | 0,620 / **0,647** | 0,622 / 0,634 |
| v2.1, k = 1 | 0,615 / **0,642** | 0,603 / 0,610 |
| v2.2 (11 khía cạnh), k = 3 | 0,634 / **0,660** | 0,630 / 0,645 |
| v2.2 (11 khía cạnh), k = 1 | 0,629 / **0,655** | 0,611 / 0,622 |
| **v2.3 (sửa theo dev), k = 3** | 0,630 / **0,656** | 0,632 / 0,644 |
| v2.3 (sửa theo dev), k = 1 | 0,626 / **0,652** | 0,611 / 0,622 |

Ở mọi phiên bản, Q(i) đều cao hơn S_Aspect ở nhóm thưa. Nếu không có D′, không thể khẳng định phần "khớp sở thích" có đóng góp.

**AUC giảm khi luật đúng hơn.** Bỏ "screen protector" làm AUC nhóm thưa giảm khoảng 0,01. Lý do: trước khi sửa, người hay mua miếng dán màn hình có hồ sơ nặng về Display, và các miếng dán khác cũng có Display. Như vậy một phần tín hiệu của S_Aspect thực ra là **khớp loại sản phẩm**, không phải khớp ý kiến. Đây là điểm cần nêu khi trả lời RQ3, và là thêm một lý do để giữ cấu hình D′. Luật v2.3 lặp lại hiện tượng này: bỏ các cụm "camera hole", "camera visor" (đặc trưng của ốp lưng) làm AUC nhóm thưa giảm thêm 0,004, dù độ chính xác trên dev tăng.

**Phép thử bỏ từng khía cạnh mới** (`scripts/07b_aspect_ablation.py`, k = 3, nhóm thưa, luật v2.3):

| Biến thể | SP thưa có s ≠ 0 | Cặp đúng có S_Aspect ≠ 0 | AUC S_Aspect | AUC Q(i) |
| --- | --- | --- | --- | --- |
| 8 khía cạnh gốc | 62,8% | 63,3% | 0,620 | 0,645 |
| 8 + Lắp đặt | 64,6% | 64,5% | 0,620 | 0,647 |
| 8 + Bảo vệ | 65,1% | 64,5% | 0,619 | 0,644 |
| 8 + Độ bám / giữ | 65,3% | 65,7% | 0,633 | 0,658 |
| **11 khía cạnh** | **68,8%** | **67,8%** | **0,630** | 0,656 |

Kết luận:
- Cả 3 khía cạnh mới đều tăng độ phủ hồ sơ của sản phẩm thưa, và không khía cạnh nào làm giảm AUC.
- Chỉ *Độ bám / giữ* làm tăng AUC (+0,013). Một phần mức tăng này có thể lại là khớp loại sản phẩm (người hay mua giá đỡ nam châm), giống trường hợp "screen protector". D′ sẽ cho biết.
- *Lắp đặt* và *Bảo vệ* được giữ chủ yếu vì độ phủ và vì cho lời giải thích dễ hiểu với ốp lưng và miếng dán.

---

## 6. Link Analysis: đồ thị dị thể và Personalized PageRank

### 6.1. Cấu trúc đồ thị

| Loại cạnh | Trọng số | Ghi chú |
| --- | --- | --- |
| Người dùng – Sản phẩm | 1 cho mỗi tương tác trong train | Vô hướng |
| Người dùng – Khía cạnh | Số review của người dùng có nhắc khía cạnh | Không âm |
| Sản phẩm – Khía cạnh | **Chỉ số lần được khen** (n⁺) | PageRank không nhận trọng số âm; ý kiến chê đã được dùng trong S_Aspect |

Không thêm cạnh bought_together hay cạnh nội dung **[KN]**. Quy mô đồ thị: khoảng 42,9k nút người dùng, 78–83k nút sản phẩm, 11 nút khía cạnh và khoảng 260k cạnh người dùng–sản phẩm, nên ma trận thưa của scipy xử lý thoải mái.

### 6.2. Xử lý nút hub

Chỉ có 11 nút khía cạnh, mỗi nút nối với hàng chục nghìn nút khác. Nếu để nguyên, PPR sẽ dồn điểm qua các nút này về sản phẩm phổ biến. Cách xử lý:

- Nhân trọng số mọi cạnh tới nút khía cạnh với một hệ số λ ∈ {0; 0,1; 0,3; 0,5}, chọn trên validation. Riêng λ = 0 nghĩa là PPR chỉ chạy trên đồ thị người dùng–sản phẩm, đây cũng là một dòng ablation.
- Chuẩn hóa theo hàng (ma trận chuyển ngẫu nhiên).
- Báo cáo mức trùng giữa top-20 của PPR và top-20 của Popularity, để thấy PPR có bị kéo về sản phẩm phổ biến không.

### 6.3. Tính PPR

- Vector khởi tạo của người dùng u: toàn bộ xác suất đặt ở nút người dùng u **[CHỐT ở bản 3.2]**.
- Xác suất quay lại điểm khởi tạo là 0,15; chạy power iteration 20–30 vòng hoặc tới khi hội tụ.
- **Tính theo lô:** gom 512 người dùng thành một ma trận khởi tạo rồi nhân ma trận thưa. Chỉ cần tính cho khoảng 12k người dùng được đánh giá. Cài đặt ở `aspectrec/graph.py`: chạy bằng torch trên GPU nếu có, không thì scipy; test so với nghiệm giải tích trên đồ thị nhỏ.
- **Đã kiểm tra trên dữ liệu thật:** đồ thị giai đoạn validation có 120.147 nút (41.624 người dùng, 78.512 sản phẩm, 11 khía cạnh); 524.664 phần tử khác 0 khi λ = 0 và 1.313.956 khi có nút khía cạnh.
- Lấy điểm PPR của các nút sản phẩm, loại sản phẩm người dùng đã tương tác trong train.

---

## 7. Mô hình gợi ý

### 7.1. Baseline

| ID | Mô hình | Cài đặt |
| --- | --- | --- |
| B1 | Popularity | Số tương tác trong train, cùng một danh sách cho mọi người dùng |
| B2 | BPR-MF | `aspectrec/cf.py`, embedding 64, early stopping theo NDCG@10 trên validation |
| B3 | LightGCN | `aspectrec/cf.py`, embedding 64, thử 2 và 3 lớp lan truyền, early stopping như trên. **Baseline mạnh** |

Hạn chế tinh chỉnh: tối đa khoảng 6 cấu hình cho mỗi mô hình.

**Tự cài thay vì dùng RecBole (bản 3.1):**
- Nhóm cần giữ đúng cách chia theo thời gian, chấm theo nhóm thưa/dày bằng **cùng một bộ chấm** cho mọi cấu hình A–E (`aspectrec/evaluate.py`), và lấy embedding ra để gộp điểm ở mục 7.2. Với RecBole, cả ba việc đều phải viết thêm code vòng ngoài.
- RecBole ít được cập nhật gần đây, nên dễ gặp lỗi tương thích với torch và scipy bản mới trên Colab. Nhóm chưa thử trực tiếp điều này.
- Mô hình theo đúng bài báo LightGCN: không có ma trận biến đổi và hàm kích hoạt, embedding cuối là trung bình các lớp 0..K, loss BPR với một mẫu âm lấy đều, L2 trên embedding gốc. Test so lan truyền thưa với phép nhân ma trận dày (`tests/test_cf_torch.py`, chạy trên CI).
- Chạy: Phần 1 của `notebooks/aspectrec_pipeline.ipynb` (lưới 4 cấu hình BPR-MF và 4 cấu hình LightGCN, còn 2 suất dự phòng).

**Bộ chấm `aspectrec/evaluate.py`:**
- Xếp hạng trên toàn bộ sản phẩm của dữ liệu học, đã loại sản phẩm người dùng đã tương tác; hòa điểm phá theo chỉ số sản phẩm nên kết quả tất định.
- Trả về Recall@10/20/50/100, NDCG@10, thứ hạng trung vị của sản phẩm đúng tốt nhất, số lượt trúng tuyệt đối trong top-10 theo từng nhóm, và bảng theo người dùng cho bootstrap.
- Kiểm chứng: số người dùng và số đáp án theo nhóm khớp mục 3.4 (test: 4.718 / 7.388 / 5.544 người dùng), và Popularity cho đúng các số đo bằng script kiểm tra độc lập trước đó.

**Mốc tham chiếu từ chạy thử:** Popularity trên validation đạt NDCG@10 = 0,0040 trên toàn bộ, 0,0076 trên nhóm dày và **đúng 0 trên nhóm thưa**. Recall@100 lần lượt là 0,027 / 0,057 / 0; thứ hạng trung vị của sản phẩm đúng tốt nhất ở nhóm thưa là 20.335 trên 78.512 sản phẩm. Không sản phẩm thưa nào lọt vào top phổ biến, nên đây là cận dưới tự nhiên của nhóm thưa.

### 7.2. Hệ thống lai

```latex
\text{Score}(u, i) = z\big(S_{\text{LightGCN}}(u,i)\big) + \beta \cdot z\big(S_{\text{PPR}}(u,i)\big) + \gamma \cdot z\big(S_{\text{Aspect}}(u,i)\big)
```

- z(·) là chuẩn hóa z-score theo từng người dùng trên toàn bộ sản phẩm, để ba thành phần cùng thang đo.
- β, γ ∈ {0; 0,1; 0,3; 0,5; 1}, kết hợp với λ ở mục 6.2 và k ở mục 5.2. Chọn bộ có NDCG@10 cao nhất trên validation, và báo cáo kèm bộ tốt nhất theo NDCG@10 của nhóm thưa nếu hai bộ khác nhau.
- Toàn bộ điểm là ma trận người dùng × sản phẩm (khoảng 12k × 80k, xử lý theo lô người dùng), nên xếp hạng được trên toàn bộ sản phẩm, không cần bước sinh ứng viên.
- **Cài đặt (`aspectrec/pipeline.py`, `aspectrec/evaluate.grid`):** mỗi lô người dùng tính và chuẩn hóa z mỗi thành phần một lần (LightGCN; PPR với λ ∈ {0; 0,1; 0,3; 0,5}; S_Aspect và Q(i) với k ∈ {1, 3}), rồi chấm cùng lúc 137 tổ hợp: A; B (4 giá trị β); C (β × 3 giá trị λ > 0); D và D′ (γ × k); E (β × γ × λ × k = 96); và từng thành phần đứng riêng để phân tích. Lưới β, γ dùng {0,1; 0,3; 0,5; 1}; giá trị 0 ứng với cấu hình đơn giản hơn nên không lặp lại.

### 7.3. Các cấu hình so sánh (ablation)

| ID | Cấu hình | Trả lời |
| --- | --- | --- |
| A | LightGCN | Mốc CF (RQ1) |
| B | LightGCN + PPR (λ = 0, chỉ đồ thị người dùng–sản phẩm) | PPR thuần đóng góp gì (RQ2) |
| C | LightGCN + PPR (có nút khía cạnh) | Đường đi qua khía cạnh đóng góp gì (RQ2, RQ3) |
| D | LightGCN + Aspect | Điểm khớp khía cạnh đóng góp gì khi không có PPR (RQ3) |
| **D′** | **LightGCN + Q(i)** (mục 5.4), cùng cách chọn γ | **Phần đóng góp của D có phải chỉ là chất lượng chung không (RQ3)** |
| E | LightGCN + PPR (có nút khía cạnh) + Aspect | **Hệ thống đề xuất** |

Popularity và BPR-MF được báo cáo kèm làm mốc tham chiếu.

---

## 8. Giao thức đánh giá

### 8.1. Chỉ số

- **Chính:** Recall@10, Recall@20 và NDCG@10, xếp hạng trên toàn bộ sản phẩm có trong dữ liệu học và loại sản phẩm người dùng đã tương tác.
- **Phụ, cho nhóm thưa [KN]:** Recall@50, Recall@100 và thứ hạng trung vị của sản phẩm đúng. Lý do: dữ liệu học có 83k sản phẩm, trong đó 86% thuộc nhóm thưa, nên rất ít sản phẩm thưa lọt vào top-10 của bất kỳ mô hình nào. ΔNDCG@10 có thể chỉ dựa vào vài chục lượt trúng. Các chỉ số phụ cho thấy sản phẩm đúng có được đẩy lên gần đầu hay không, kể cả khi chưa vào được top-10.

### 8.2. Chỉ số theo nhóm sản phẩm

Xếp hạng luôn trên **toàn bộ** sản phẩm. Khi tính cho nhóm g, chỉ giới hạn tập đáp án đúng vào sản phẩm thuộc nhóm g:

```latex
\text{Recall}_g@K = \frac{1}{|U_g|}\sum_{u \in U_g} \frac{|\text{top-}K(u) \cap T_g(u)|}{|T_g(u)|}
```

Trong đó T_g(u) là các sản phẩm thuộc nhóm g mà u tương tác ở test, U_g là những người dùng có T_g(u) khác rỗng. NDCG_g@10 tính tương tự. Báo cáo kèm |U_g| và tổng số tương tác của mỗi nhóm. Trên test, |U_thưa| = 4.718 và |U_dày| = 7.388 (mục 3.4).

### 8.3. Kiểm định

Bootstrap theo người dùng: 1.000 lần lấy mẫu lặp, tính khoảng tin cậy 95% cho ΔNDCG@10 và ΔRecall@100 giữa E và A, chạy riêng cho nhóm thưa và cho toàn bộ. Làm tương tự cho cặp D và D′. Báo cáo kèm số lượt trúng tuyệt đối trong top-10 của nhóm thưa ở mỗi mô hình, để người đọc thấy khoảng tin cậy dựa trên bao nhiêu sự kiện.

### 8.4. Đánh giá lời giải thích

Hai người chấm 30 gợi ý của hệ thống E. Mỗi gợi ý kiểm tra hai câu: câu bằng chứng có thật sự nói tốt về khía cạnh được nêu không, và khía cạnh đó có đúng là điều người dùng từng nhắc tới không. Báo cáo tỷ lệ đúng.

File chấm: `gold/giai_thich/cham_giai_thich_A.xlsx` và `_B.xlsx` (30 gợi ý lấy ngẫu nhiên từ lần chạy test). Chấm xong chạy `python scripts/13_explanations.py score gold/giai_thich` để có tỷ lệ đúng từng tiêu chí và kappa.

---

## 9. Lời giải thích và demo

### 9.1. Sinh lời giải thích

Với sản phẩm i được gợi ý cho người dùng u:

1. Chọn khía cạnh a* có w_u(a)·s_i(a) lớn nhất, với điều kiện s_i(a) > 0.
2. Lấy câu bằng chứng dương có điểm cao nhất của a* trong review train của i.
3. Lấy một câu của chính u có nhắc a* để làm ngữ cảnh.
4. Điền vào mẫu cố định: *"Gợi ý vì bạn hay nhắc tới **pin**; người mua sản phẩm này nói: 'The battery easily lasts two days.'"*

Nếu không có khía cạnh nào thỏa điều kiện, ghi rõ: "Gợi ý dựa trên hành vi của người dùng tương tự". Không bịa lời giải thích.

### 9.2. Demo Streamlit

Demo chỉ đọc kết quả tính sẵn (parquet), không chạy mô hình bên trong.

1. Chọn người dùng → xem lịch sử mua và biểu đồ radar hồ sơ khía cạnh.
2. Top-10 của hệ thống E, mỗi dòng có biểu đồ đóng góp của ba thành phần.
3. Thẻ giải thích kèm câu trích.
4. So sánh top-10 của LightGCN và của hệ thống E, tô màu sản phẩm thuộc nhóm thưa.
5. Tab Opinion Mining: dán một review tiếng Anh → hiện khía cạnh, cảm xúc, từ cảm xúc được khớp và phủ định được phát hiện. Tab này chạy trực tiếp vì phương pháp từ điển rất nhẹ.

---

## 10. Kết quả kỳ vọng

Phần này nêu giả thuyết và cách diễn giải. **Đây không phải dự đoán số liệu.** Mọi kết quả, kể cả khi giả thuyết bị bác bỏ, đều hợp lệ nếu có phân tích.

### 10.1. Giả thuyết

| ID | Giả thuyết | Dấu hiệu xác nhận | Nếu không đúng thì kiểm tra gì |
| --- | --- | --- | --- |
| H1 | Mọi baseline CF đều kém hẳn trên nhóm thưa so với nhóm dày | NDCG_thưa thấp hơn rõ NDCG_dày ở cả B1–B3 (đã thấy với Popularity: 0 so với 0,0076) | Nếu không chênh: định nghĩa nhóm hoặc số mẫu có vấn đề |
| H2 | PPR thuần (B) chỉ cải thiện ít so với LightGCN, vì cả hai cùng lan truyền trên đồ thị người dùng–sản phẩm | ΔNDCG của B so với A nhỏ, khoảng tin cậy có thể chứa 0 | Mức trùng top-20 giữa PPR và LightGCN |
| H3 | Nút khía cạnh (C) và điểm khớp khía cạnh (D) giúp nhóm thưa nhiều hơn nhóm dày | ΔNDCG_thưa > ΔNDCG_dày, hoặc ΔRecall@100_thưa > ΔRecall@100_dày | Độ phủ hồ sơ của nhóm thưa (luật v2.3: 75%); hiệu ứng k đẩy sản phẩm dày lên (mục 5.2) |
| H4 | Hệ thống E tốt nhất trên nhóm thưa, ngang LightGCN trên nhóm dày | ΔRecall@100_thưa(E − A) > 0 với khoảng tin cậy 95% không chứa 0; ΔNDCG@10_thưa cùng dấu | Bảng ablation C, D để xem thành phần nào gây giảm; số lượt trúng tuyệt đối |
| H5 | Phương pháp từ điển có precision phát hiện khía cạnh cao hơn recall | P > R trên tập gold | Phân tích lỗi khía cạnh ẩn |
| **H6** | Khớp sở thích cá nhân mang thêm thông tin ngoài chất lượng chung | D tốt hơn D′ trên nhóm thưa | Nếu D ≈ D′: tín hiệu khía cạnh chỉ đóng vai trò prior chất lượng. Đây vẫn là kết quả hợp lệ, cần nêu rõ khi trả lời RQ3 |

### 10.2. Ngưỡng mục tiêu [KN]

Các ngưỡng dưới đây là mục tiêu, không phải dự đoán:

| Mục tiêu | Ngưỡng |
| --- | --- |
| F1 phát hiện khía cạnh trên tập test của nhóm | ≥ 0,6. Nếu thấp hơn, chỉ giữ các khía cạnh có precision ≥ 0,7 khi dựng hồ sơ |
| Độ phủ hồ sơ sản phẩm trong nhóm thưa | ≥ 30%. Luật v2.3 đạt 75,2%; báo cáo lại con số sau khi chốt từ điển |
| ΔRecall@100 nhóm thưa (E so với A) | > 0, khoảng tin cậy 95% không chứa 0 |
| ΔNDCG@10 nhóm thưa (E so với A) | > 0; báo cáo khoảng tin cậy và số lượt trúng, chấp nhận khoảng tin cậy chứa 0 nếu số lượt trúng quá ít |
| Lời giải thích đúng (mục 8.4) | ≥ 70% |
| Demo | Mỗi thao tác < 1 giây |

### 10.3. Bảng kết quả sẽ có trong báo cáo

**Bảng 0 — Thống kê dữ liệu:** các số liệu ở mục 3.2–3.4. Đã có sẵn trong `stats.json`.

**Bảng 1 — Chất lượng Opinion Mining:**

| Tập gold | P khía cạnh | R khía cạnh | F1 khía cạnh | F1 bộ (khía cạnh, cảm xúc) | Macro-F1 cảm xúc |
| --- | --- | --- | --- | --- | --- |
| Nhóm tự gán — dev 30, luật v2.2 (trước khi sửa theo dev) | 0,65 | 0,62 | 0,64 | 0,37 | 0,46 (3 lớp) |
| Nhóm tự gán — dev 30, luật v2.3 (đã sửa theo dev, lạc quan) | 0,71 | 0,65 | 0,68 | 0,43 | 0,49 (3 lớp) |
| Nhóm tự gán — dev 30, luật v3 (đã mở rộng cụm ứng viên, lạc quan) | 0,72 | 0,69 | 0,70 | 0,46 | 0,50 (3 lớp) |
| Nhóm tự gán — test 70, luật v3 (chạy một lần) | 0,61 | 0,70 | 0,65 | 0,39 | 0,45 (3 lớp) |
| Hu & Liu (điện thoại, nhãn ánh xạ được; luật v2.3) | 0,61 | 0,65 | 0,63 | 0,59 | 0,87 (2 lớp) |

**Bảng 2 — Gợi ý theo nhóm trên tập test (NDCG@10 / Recall@20 / Recall@100), đã chạy ngày 12/12/2026:**

Test có 11.650 người dùng được chấm: 4.718 người có sản phẩm thưa trong tập test (6.590 lượt), 7.388 người có sản phẩm dày (13.003 lượt). Xếp hạng trên toàn bộ 83.021 sản phẩm của train + val. Tham số mỗi cấu hình chọn trên validation theo NDCG@10 toàn bộ (mục 7.3); dòng cuối chọn theo NDCG@10 nhóm thưa.

| Mô hình | Toàn bộ | Thưa (1–5) | Dày (> 5) | Lượt trúng top-10, thưa | Thứ hạng trung vị, thưa |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0,0034 / 0,0086 / 0,0331 | 0,0000 / 0,0000 / 0,0000 | 0,0063 / 0,0177 / 0,0686 | 0 | 22.594 |
| BPR-MF | 0,0018 / 0,0047 / 0,0149 | 0,0000 / 0,0002 / 0,0007 | 0,0034 / 0,0096 / 0,0326 | 0 | 25.140 |
| A — LightGCN | 0,0086 / 0,0198 / 0,0535 | 0,0001 / 0,0008 / 0,0017 | 0,0170 / 0,0418 / 0,1129 | 1 | 9.752 |
| B — + PPR (λ = 0), β = 0,1 | 0,0090 / 0,0205 / 0,0547 | 0,0002 / 0,0008 / 0,0025 | 0,0178 / 0,0433 / 0,1153 | 3 | 9.733 |
| C — + PPR (có khía cạnh), β = 0,1, λ = 0,1 | 0,0089 / 0,0203 / 0,0545 | 0,0001 / 0,0006 / 0,0024 | 0,0176 / 0,0429 / 0,1147 | 2 | 9.748 |
| D — + Aspect, γ = 0,1, k = 1 | 0,0088 / 0,0194 / 0,0541 | 0,0001 / 0,0004 / 0,0019 | 0,0172 / 0,0418 / 0,1142 | 1 | 9.779 |
| D′ — + Q(i), γ = 0,1, k = 3 | 0,0087 / 0,0197 / 0,0531 | 0,0001 / 0,0004 / 0,0017 | 0,0172 / 0,0418 / 0,1126 | 1 | 9.895 |
| E — Đề xuất, β = γ = λ = 0,1, k = 1 | 0,0089 / 0,0200 / 0,0547 | 0,0001 / 0,0006 / 0,0022 | 0,0176 / 0,0428 / 0,1151 | 1 | 9.796 |
| E — chọn theo nhóm thưa, β = 1, γ = λ = 0,1, k = 1 | 0,0093 / 0,0210 / 0,0566 | 0,0005 / 0,0018 / 0,0049 | 0,0182 / 0,0441 / 0,1174 | 7 | 9.916 |

**Kiểm định bootstrap trên test** (1.000 lần lấy mẫu lại theo người dùng, khoảng tin cậy 95%; "có" nghĩa là khoảng không chứa 0):

| So sánh | ΔNDCG@10 toàn bộ | ΔNDCG@10 dày | ΔRecall@100 thưa | Lượt trúng top-10 thưa |
| --- | --- | --- | --- | --- |
| B − A | +0,0004 [0,0001; 0,0006] có | +0,0008 [0,0003; 0,0012] có | +0,0008 [0,0002; 0,0017] có | 3 so với 1 |
| C − B | −0,0001 [−0,0003; 0,0000] | −0,0002 [−0,0005; 0,0001] | −0,0001 [−0,0003; 0,0000] | 2 so với 3 |
| D − A | +0,0001 [−0,0000; 0,0003] | +0,0002 [−0,0001; 0,0005] | +0,0002 [0,0000; 0,0006] | 1 so với 1 |
| D − D′ | +0,0000 [−0,0001; 0,0001] | −0,0000 [−0,0002; 0,0002] | +0,0002 [0,0000; 0,0006] | 1 so với 1 |
| E − A | +0,0003 [0,0001; 0,0005] có | +0,0006 [0,0002; 0,0010] có | +0,0005 [0,0000; 0,0011] | 1 so với 1 |

Riêng D − D′ trên Recall@100 toàn bộ: +0,0010 [0,0002; 0,0019], có ý nghĩa. Số liệu đầy đủ ở `results/kaggle_2026-12-12/`.

**Bảng 3 — Mức trùng top-20 với Popularity** (2.000 người dùng validation): LightGCN 0,17; PPR λ = 0 là 0,04; PPR λ = 0,1 là 0,13. Độ phủ hồ sơ và số lượt trúng ở mục 5 và Bảng 2. Chưa đo mức trùng giữa PPR và LightGCN.

### 10.4. Kết quả so với giả thuyết

**Phương pháp đề xuất (E) tốt hơn LightGCN một chút trên toàn bộ, nhưng phần tốt hơn đến từ PPR, không đến từ khía cạnh.** E ngang B (0,0089 so với 0,0090), còn hai thành phần khía cạnh không giúp thêm: C không hơn B, D không hơn A, D không hơn D′ ở NDCG@10.

| ID | Kết quả | Bằng chứng |
| --- | --- | --- |
| H1 | **Xác nhận** | NDCG@10 nhóm thưa gần bằng 0 ở mọi baseline (LightGCN 0,0001 so với 0,0170 nhóm dày). LightGCN chỉ trúng 1 lượt trong 6.590 lượt mua sản phẩm thưa |
| H2 | **Đúng một phần** | B hơn A ít (+4,5% NDCG@10) nhưng khoảng tin cậy không chứa 0, kể cả Recall@100 nhóm thưa. PPR λ = 0 ít thiên về sản phẩm phổ biến hơn hẳn LightGCN (trùng top-20 với Popularity 0,04 so với 0,17), nên hai thành phần bổ sung cho nhau |
| H3 | **Bác bỏ** | C − B âm ở cả ba nhóm, D − A ở nhóm thưa xấp xỉ 0. Trên validation, tăng λ làm giảm lượt trúng nhóm thưa (với β = 1: λ = 0 trúng 14, λ = 0,1 trúng 10, λ = 0,5 trúng 4) và làm PPR giống Popularity hơn (trùng 0,04 lên 0,13). Mình đoán nút khía cạnh thành "trạm trung chuyển": sản phẩm nhiều review có nhiều cạnh nối tới khía cạnh với trọng số n⁺ lớn, nên bước ngẫu nhiên qua khía cạnh dễ rơi vào sản phẩm phổ biến |
| H4 | **Không đạt** với E chọn theo toàn bộ: ΔRecall@100 thưa +0,0005, khoảng [0,0000; 0,0011] | Phân tích bổ sung (sau khi xem test): E chọn theo nhóm thưa (β = 1) hơn A có ý nghĩa, Recall@100 thưa +0,0033 [0,0018; 0,0049], nhóm dày không giảm. Nhưng B với β = 1, không có khía cạnh, còn tốt hơn: +0,0047 [0,0029; 0,0066], và E\* kém B\* có ý nghĩa ở Recall@100 thưa (−0,0015 [−0,0025; −0,0005]). Phần cải thiện đến từ trọng số PPR lớn |
| H5 | **Bác bỏ** | Test 70 review, luật v3: P 0,61 < R 0,70 (Bảng 1) |
| H6 | **Không xác nhận ở nhóm thưa** | D − D′ ở nhóm thưa bằng 0 (cùng 1 lượt trúng). Trên toàn bộ, Recall@100 của D hơn D′ có ý nghĩa (+0,0010), nên có dấu hiệu cá nhân hóa yếu ở top-100, chủ yếu ở nhóm dày. Trả lời RQ3: tín hiệu khía cạnh gần như không thêm thông tin ngoài CF và PPR; phần nhỏ có được giống prior chất lượng nhiều hơn là khớp sở thích |

**Đánh đổi giữa toàn bộ và nhóm thưa (validation).** Lưới tham số cho thấy tăng β đổi độ chính xác toàn bộ lấy khả năng chạm tới sản phẩm thưa:

| Cấu hình (validation) | NDCG@10 toàn bộ | NDCG@10 thưa | Lượt trúng thưa | Recall@100 thưa | NDCG@10 dày |
| --- | --- | --- | --- | --- | --- |
| A — LightGCN | 0,0083 | 0,0003 | 2 | 0,0041 | 0,0168 |
| B, β = 0,1 | 0,0086 | 0,0005 | 4 | 0,0041 | 0,0172 |
| B, β = 0,5 | 0,0086 | 0,0009 | 8 | 0,0074 | 0,0171 |
| B, β = 1 | 0,0078 | 0,0012 | 14 | 0,0093 | 0,0151 |
| PPR λ = 0 đứng riêng | 0,0055 | 0,0017 | 22 | 0,0154 | 0,0101 |

β = 0,5 cho NDCG@10 toàn bộ bằng β = 0,1 ở bốn chữ số thập phân mà gấp đôi lượt trúng nhóm thưa. Quy tắc chọn "NDCG@10 toàn bộ cao nhất" gần như phẳng ở vùng này nên chọn β nhỏ. Đây là quan sát sau khi xem kết quả, chỉ nên nêu trong phần thảo luận, không dùng để chọn lại tham số. Với D và D′, tăng γ làm giảm đều mọi chỉ số, và γ được chọn nằm ở biên dưới của lưới (0,1).

**BPR-MF kém Popularity** (0,0018 so với 0,0034 trên test). Đường học cho thấy NDCG@10 validation đạt đỉnh rồi giảm, nên không phải do dừng sớm. Có lẽ dữ liệu quá thưa để MF học tốt nếu không lan truyền qua nhiều bước. LightGCN, vốn lan truyền 3 bước, gấp 2,5 lần Popularity.

**So với ngưỡng mục tiêu (mục 10.2):** F1 phát hiện khía cạnh 0,65, đạt. Độ phủ hồ sơ nhóm thưa 79% (luật v3), đạt. ΔRecall@100 thưa của E − A không đạt, vì khoảng tin cậy chạm 0. ΔNDCG@10 thưa của E − A là +0,00004, dương về hình thức nhưng cả hai chỉ trúng 1 lượt nên không có ý nghĩa. Lời giải thích đúng cả hai tiêu chí 71,7% (trung bình hai người chấm, 30 gợi ý, kappa 0,75), vừa đạt; lỗi tập trung ở khía cạnh Vừa vặn (đúng 44%). Demo đổi người dùng mất trung vị 0,83 giây, chậm nhất 1,25 giây (đo phía máy chủ bằng công cụ kiểm thử của Streamlit, chưa tính thời gian trình duyệt vẽ), gần đạt mục tiêu dưới 1 giây.
**Hình:** ΔNDCG và ΔRecall@100 kèm khoảng tin cậy theo nhóm; phân bố số tương tác của sản phẩm; số tương tác theo tháng (cho thấy lý do cắt tại 31/3/2023); ví dụ lời giải thích.

---

## 11. Kế hoạch 14 ngày

Dữ liệu đã chia sẵn (`data/w18_all_end0331/`, dạng `.pkl`). Ngày 1 cả nhóm chốt **schema các file trung gian**: `interactions_{train,val,test}.parquet`, `review_aspects.parquet`, `user_profile.parquet`, `item_profile.parquet`, `scores_{model}.parquet`. Từ đó mỗi người làm song song trên schema chung.

**Môi trường [KN]:** trên máy đã dùng để kiểm tra, Windows Application Control chặn module Parquet/Feather của pyarrow và chặn `pip`. Ngày 1, mỗi thành viên chạy thử `import torch, spacy, pyarrow.parquet`. Ai bị chặn thì làm trên Colab hoặc Kaggle (chuyển `.pkl` sang Parquet bằng một dòng `pd.read_pickle(...).to_parquet(...)`).

**Đã làm trước khi bắt đầu (11/12/2026):** nhờ phần này, TV2 và TV4 có thể dồn thời gian sang tập gold, gán ứng viên đặc trưng và phần đồ thị.

- Khung repo và schema chốt trong `aspectrec/schema.py`.
- Khung demo Streamlit chạy bằng dữ liệu giả; CI/CD.
- Opinion Mining v2.1, tương ứng Bước 1, 3, 4, 5, 6 của mục 4.3, đã chạy trên toàn bộ review train.
- Hồ sơ người dùng và sản phẩm (k = 1 và 3).
- Danh sách 350 cụm ứng viên cho Bước 2.

| Ngày | TV1 — Dữ liệu và đánh giá | TV2 — Opinion Mining | TV3 — Gợi ý (Long) | TV4 — Đồ thị, tích hợp, demo |
| --- | --- | --- | --- | --- |
| 1 | Chuyển dữ liệu đã chia sang Parquet, kiểm tra lại `stats.json`, test chống rò rỉ | Taxonomy đã sửa, tải spaCy; Bước 1 trên toàn bộ review train | Kiểm tra torch trên Colab, chạy thử trên dữ liệu thật | Chốt schema, khung repo |
| 2 | Script metric và chỉ số theo nhóm (kể cả Recall@100, thứ hạng trung vị) | Đếm danh từ phổ biến, gán tay 300 cụm | Popularity, BPR-MF | Khung Streamlit với dữ liệu giả; code dựng đồ thị |
| 3 | Chọn 100 review gold (phân tầng theo rating), viết guideline gán nhãn | Bước 3–4 bản đầu (đã gồm các sửa ở mục 4.3) | LightGCN | PPR theo lô trên đồ thị người dùng–sản phẩm |
| 4 | Bảng baseline trên validation; gán 50 review chung | Gán gold 100 review (cùng TV1 gán 50 review chung) | Tinh chỉnh LightGCN (≤ 6 cấu hình) | Kiểm tra tốc độ PPR |
| 5 | Kappa; ánh xạ nhãn Hu & Liu (~1 giờ) | Sửa luật trên dev; chạy trên toàn bộ review train | Xuất điểm LightGCN ra parquet | Thêm nút khía cạnh, chạy PPR với từng giá trị λ |
| 6 | Kiểm tra độ phủ | Hồ sơ người dùng và sản phẩm, S_Aspect (k = 1 và 3), Q(i) | Code gộp điểm, z-score | Code sinh lời giải thích |
| **7** | **Mốc nội bộ: đủ 3 thành phần điểm và Q(i) trên validation** | | | |
| 8 | Grid search β, γ, λ, k | Đánh giá trên tập test gold (Bảng 1) | Grid search (cùng TV1); cấu hình D′ | Demo đọc dữ liệu thật |
| 9 | Huấn luyện lại trên train + val, chạy test | Phân tích lỗi Opinion Mining | Chạy A–E và D′ trên test | Sinh lời giải thích cho kết quả test |
| 10 | Bảng 2, bootstrap (NDCG@10, Recall@100) | Viết mục Opinion Mining | Phân tích độ trùng, ablation, D so với D′ | Tab Opinion Mining trong demo |
| 11 | Hình, kiểm tra tái lập | Chấm lời giải thích (cùng TV4) | Phân tích lỗi gợi ý | Chấm lời giải thích, hoàn thiện demo |
| 12–13 | Ghép báo cáo | Slide phần mình | Slide phần mình | Slide demo, quay video dự phòng |
| 14 | Tổng duyệt thuyết trình | | | |

**Đường cắt nếu trễ** (theo thứ tự): bỏ tab Opinion Mining trong demo → bỏ tập gold Hu & Liu, chỉ giữ gold của nhóm → bỏ cấu hình D → giảm grid search (cố định k = 3). **Không cắt:** LightGCN, PPR, S_Aspect, **D′**, Bảng 2 theo nhóm, chống rò rỉ dữ liệu.

---

## 12. Rủi ro và cách xử lý

| Rủi ro | Ảnh hưởng | Cách xử lý |
| --- | --- | --- |
| ~~Dữ liệu quá lớn~~ | — | **Đã xử lý:** dữ liệu sau lọc có 328k tương tác, đã chia sẵn |
| ~~Nhóm thưa có quá ít mẫu test~~ | — | **Đã xử lý:** \|U_thưa\| = 4.718 nhờ không lấy mẫu; nếu cần thì nới nhóm thành 1–10 tương tác (6.381 người dùng) |
| Metric nhóm thưa rất nhỏ, ít lượt trúng | Khoảng tin cậy của ΔNDCG@10 rộng, khó kết luận H4 | Recall@100 và thứ hạng trung vị làm chỉ số phụ; báo cáo số lượt trúng tuyệt đối |
| S_Aspect chỉ hoạt động như prior chất lượng | Không trả lời được RQ3 | Cấu hình D′; chạy thử đã cho thấy Q(i) mạnh ngang S_Aspect |
| Làm mượt k đẩy sản phẩm dày lên | S_Aspect không giúp nhóm thưa | Thử k = 1; báo cáo max\|s_i(a)\| theo nhóm |
| Từ điển bỏ sót khía cạnh ẩn hoặc khớp nhầm | Recall thấp; nhiễu do "case", "power", "fast shipping", "screen protector" | Đã sửa taxonomy và luật (mục 4.2–4.3); mở rộng bằng danh từ phổ biến |
| Sản phẩm thưa có ít review | Thiếu hồ sơ sản phẩm | Fallback = 0; luật v2.3 cho thấy 25% sản phẩm thưa thiếu hồ sơ, báo cáo theo nhóm |
| PPR bị kéo về sản phẩm phổ biến | Không giúp nhóm thưa | Hệ số λ, chuẩn hóa, báo cáo mức trùng với Popularity |
| Môi trường chặn thư viện (pyarrow Parquet, pip, có thể cả torch) | Không chạy được BPR-MF và LightGCN trên máy cá nhân | Kiểm tra ngày 1; dùng Colab hoặc Kaggle |
| Không cải thiện | Giả thuyết H4 bị bác bỏ | Vẫn hợp lệ: dùng ablation, D′ và độ phủ để giải thích |
| Tích hợp trễ | Demo không kịp | Schema chốt ngày 1, demo dùng dữ liệu giả từ ngày 2 |

---

## 13. Giới hạn

- Phương pháp từ điển không bắt được khía cạnh ẩn, mỉa mai và ý kiến phụ thuộc ngữ cảnh.
- Sản phẩm 0 tương tác không thể được gợi ý vì không có tín hiệu nội dung. Nhóm này chiếm khoảng ⅓ tương tác test, nên Recall toàn bộ bị chặn trên ở khoảng 0,67.
- PPR và LightGCN dùng chung cạnh người dùng–sản phẩm nên tín hiệu có phần trùng nhau.
- Dữ liệu bị cắt tại 31/3/2023 vì phần đuôi thu thập thiếu; tập test chỉ dài khoảng 1 tháng.
- Review lệch mạnh về 5 sao (67%), nên hồ sơ sản phẩm đa số dương và ít phân biệt.
- Kết quả trên một danh mục Amazon chưa chắc tổng quát sang danh mục khác.

---

## 14. Sản phẩm bàn giao

1. Repo mã nguồn có README, seed cố định, test chống rò rỉ; kèm các script chuẩn bị dữ liệu `scripts/01–06`.
2. Từ điển khía cạnh, từ điển bổ sung theo miền, tập luật, guideline gán nhãn.
3. Tập gold 100 review và ánh xạ nhãn Hu & Liu.
4. Các file parquet: review_aspects, hồ sơ người dùng, hồ sơ sản phẩm, điểm của từng mô hình.
5. Bảng 0–3 và các hình.
6. Demo Streamlit.
7. Báo cáo đủ 6 phần: Bài toán, Motivation, Baseline, Đề xuất, Đánh giá, Demo; cùng slide.

---

## 15. Tài liệu tham khảo

- Hou, Y. et al. (2024). *Bridging Language and Items for Retrieval and Recommendation* — Amazon Reviews 2023. https://amazon-reviews-2023.github.io · Bản Hugging Face: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Hu, M., & Liu, B. (2004). Mining and summarizing customer reviews. *KDD 2004.* Từ điển và dữ liệu: https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html
- Ding, X., Liu, B., & Yu, P. S. (2008). A holistic lexicon-based approach to opinion mining. *WSDM 2008.*
- Rendle, S. et al. (2009). BPR: Bayesian personalized ranking from implicit feedback. *UAI 2009.*
- He, X. et al. (2020). LightGCN: Simplifying and powering graph convolution network for recommendation. *SIGIR 2020.*
- Haveliwala, T. H. (2002). Topic-sensitive PageRank. *WWW 2002.*
- He, X. et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR.


## Kiến trúc mô hình

```
                  Review train (text)
                          │
                          ▼
          ┌───────────────────────────────┐
          │ OPINION MINING (Hu & Liu)     │  ← bước tiền xử lý, chạy 1 lần
          │ → (khía cạnh, cảm xúc, câu)   │
          │ → hồ sơ người dùng w_u(a)     │
          │ → hồ sơ sản phẩm s_i(a)       │
          └───────┬───────────────┬───────┘
                  │               │
 Tương tác train  │               │
 (ai mua gì)      │               │
   │       │      ▼               ▼
   │       │  ┌──────────────┐  ┌──────────────────┐
   │       └─▶│ Đồ thị U–I–A │  │ Điểm khớp        │
   │          │ + PPR        │  │ khía cạnh        │
   │          └──────┬───────┘  └────────┬─────────┘
   ▼                 │                   │
┌──────────┐         │                   │
│ LightGCN │         │                   │
└────┬─────┘         │                   │
     │ S_LightGCN    │ S_PPR             │ S_Aspect
     └───────────────┼───────────────────┘
                     ▼
     Score = z(S_LightGCN) + β·z(S_PPR) + γ·z(S_Aspect)
                     │
                     ▼
     Top-10 + lời giải thích (câu bằng chứng từ Opinion mining)
```

Cấu hình đối chứng D′ (mục 7.3) thay nhánh "Điểm khớp khía cạnh" bằng Q(i) không cá nhân hóa; nó không thuộc hệ thống đề xuất.

---

## Phụ lục A. Tái lập phần dữ liệu

```bash
curl -L https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Cell_Phones_and_Accessories.jsonl | gzip -1 > data/raw/Cell_Phones_and_Accessories.jsonl.gz
python scripts/01_extract_interactions.py data/raw/Cell_Phones_and_Accessories.jsonl.gz data/interim/interactions_all.pkl
python scripts/02_preprocess_split.py data/interim/interactions_all.pkl data/w18_all_end0331 --window-months 18 --min-user 5 --n-users 999999 --end-date 2023-04-01
python scripts/03_extract_texts.py data/raw/Cell_Phones_and_Accessories.jsonl.gz data/w18_all_end0331
python scripts/04_aspect_coverage.py data/w18_all_end0331 data/raw/lexicon/opinion-lexicon-English --no-case
python scripts/05_popularity_sanity.py data/w18_all_end0331
python scripts/06_aspect_signal_test.py data/w18_all_end0331 data/raw/lexicon/opinion-lexicon-English
python scripts/07_opinion_mining.py data/w18_all_end0331 --workers 10   # Opinion Mining v2.1 + hồ sơ + AUC, khoảng 1 phút
```

```bash
python scripts/07b_aspect_ablation.py data/w18_all_end0331                 # phép thử bỏ từng khía cạnh
python scripts/08_make_gold.py data/w18_all_end0331 gold                     # lấy mẫu tập gold (seed 42)
python scripts/09_eval_gold.py gold --split dev                              # chấm trên gold của nhóm (sau khi gán)
python scripts/10_eval_huliu.py "data/raw/huliu/customer review data/Nokia 6610.txt"   # chấm trên Hu & Liu
python scripts/11a_export_colab.py data/w18_all_end0331 build/colab_data      # 3 file csv.gz mang lên Colab
python scripts/11_train_cf.py data/w18_all_end0331 --model pop --out runs/pop_val   # B1, chạy được không cần torch
# B2, B3: notebooks/colab_baselines.ipynb (cần GPU)
```

Script 04 và 06 là bản regex dùng khi kiểm tra tính khả thi. Từ bản 2.1, số liệu Opinion Mining lấy từ script 07, script này dùng gói `aspectrec`.

## Phụ lục B. Thay đổi so với bản 1

| Mục | Bản 1 | Bản 2 | Lý do (số liệu ở `BAO_CAO_KHA_THI_DU_LIEU.md`) |
| --- | --- | --- | --- |
| 3.2 | 18 tháng cuối (đến 9/2023) | 1/10/2021 → 31/3/2023 | Dữ liệu sau 3/2023 thu thập thiếu |
| 3.2 | Lấy mẫu 10–15k người dùng [GĐ] | Toàn bộ 42.939 người dùng [CHỐT] | Lấy mẫu tạo "sản phẩm thưa giả" (14,8%) và giảm \|U_thưa\| gần 3 lần |
| 3.3–3.4 | Chưa có số liệu | Mốc chia, kích thước các tập và các nhóm | Đã chạy |
| 4.2 | Có "case", "power" | Bỏ hai từ này; "fast/slow" + charging → Battery | "case" chiếm 17,8% lượt khớp; "power" khớp nhầm tên máy |
| 4.3 | — | Lọc mệnh đề về giao hàng; từ khóa tự mang cảm xúc; phủ định trong cùng mệnh đề, tối đa 4 từ | Lỗi quan sát khi soi tay 25 ví dụ |
| 4.4 | Hu & Liu là tập gold chính ngang hàng | Tập phụ, chỉ chấm nhãn ánh xạ được; ánh xạ ~1 giờ | Chỉ 40 review, phần lớn nhãn ngoài taxonomy |
| 5.2 | k = 3 | k ∈ {1, 3} | k = 3 làm S_Aspect đẩy sản phẩm dày lên |
| 5.4, 7.3, H6 | — | Thêm Q(i) và cấu hình D′ | Q(i) phân biệt tốt ngang S_Aspect (AUC 0,668 so với 0,645) |
| 8.1, 8.3 | NDCG@10, Recall@10/20 | Thêm Recall@50/100 và thứ hạng trung vị cho nhóm thưa | Popularity cho NDCG@10 = 0 trên nhóm thưa; ít lượt trúng |
| 11 | Ngày 1–2 tải và làm sạch dữ liệu | Dữ liệu đã sẵn; ngày 1 kiểm tra môi trường | Đã chạy xong phần dữ liệu |
| 12–13 | — | Thêm rủi ro về metric, D′, k, môi trường; thêm giới hạn về nhóm chưa xuất hiện và phần đuôi dữ liệu | Kết quả kiểm tra |
| Kiến trúc | Sơ đồ không trong khối code | Bọc trong khối code, thêm ghi chú về D′ | Hiển thị đúng khi xem Markdown |

**Bản 2.1 (11/12/2026)**

| Mục | Bản 2 | Bản 2.1 | Lý do |
| --- | --- | --- | --- |
| 4.2, 4.3 Bước 3 | — | Bỏ qua "screen/camera/lens protector"; "cheap" về chất lượng gán vào Durability | Soi tay 60 ví dụ: "screen protector" có trong 6,7% review và bị tính vào Display |
| 4.3 Bước 1 | spaCy | Regex và lemma đơn giản, có bỏ HTML; spaCy là tùy chọn | Máy không cài được spaCy; review chứa `<br />` |
| 4.3 Bước 4 | — | "fit" động từ tự mang cảm xúc; "like" giới từ không tính; "broke easily" là âm; "quickly" + charge là dương | Lỗi quan sát khi soi tay |
| 4.2, 4.3, 5.1–5.4, 10, 12 | Số liệu bản regex | Số liệu chạy luật v2.1 trên 262k review | `scripts/07`, `opinion/stats.json` |
| 5.4 | — | Ghi chú: một phần tín hiệu S_Aspect là khớp loại sản phẩm | AUC giảm khi bỏ "screen protector" |
| 4.3 Bước 2 | — | Đã có danh sách 350 cụm ứng viên để gán tay | `opinion/feature_candidates.csv` |

**Bản 2.2 (11/12/2026)**

| Mục | Bản 2.1 | Bản 2.2 | Lý do |
| --- | --- | --- | --- |
| 4.2 | 8 khía cạnh | 11 khía cạnh: thêm Lắp đặt, Bảo vệ, Độ bám / giữ | Nổi lên từ danh sách cụm danh từ phổ biến; tần suất 12–19% review; tăng độ phủ hồ sơ sản phẩm thưa từ 62,8% lên 69,0% (mục 5.4) |
| 4.3 Bước 4 | — | "protects"/"holds" động từ tự mang cảm xúc; "bubble" tự mang cảm xúc âm; thêm "survived" vào từ điển miền | Luật cho khía cạnh mới |
| 4.4 | Kế hoạch | Đã có tập gold 100 review, file Excel gán nhãn, hướng dẫn gán nhãn, script chấm; đã chấm trên Hu & Liu | `gold/`, `scripts/08–10`, `resources/huliu_feature_map.csv` |
| 5.1–5.4, 10, 12 | Số liệu v2.1 | Số liệu v2.2; Q(i) chia cho \|A\| = 11; thêm bảng phép thử bỏ từng khía cạnh | `scripts/07`, `07b` |
| 6 | 8 nút khía cạnh | 11 nút khía cạnh | Theo taxonomy mới |

**Bản 2.3 (11/12/2026)**

| Mục | Bản 2.2 | Bản 2.3 | Lý do |
| --- | --- | --- | --- |
| 4.3 Bước 4 | Luật v2.2 | Luật v2.3: động từ sau "to" không tự mang cảm xúc; bỏ "package" khỏi bộ lọc giao hàng; luật high/low + quality/price; bỏ qua "camera hole", "attached photo"… | Lỗi trên tập dev 30 review |
| 4.4 | Tập gold chưa gán | Đã gán; kappa 0,83 / 0,82 trên 50 review chung; kết quả dev trước và sau khi sửa luật | `scripts/09_eval_gold.py` |
| 4.2, 5.1–5.4, 10, 12 | Số liệu v2.2 | Số liệu v2.3 | `scripts/07`, `07b` |

**Bản 3.1 (11/12/2026)**

| Mục | Bản 3.0 | Bản 3.1 | Lý do |
| --- | --- | --- | --- |
| 1, 7.1, 11, 12, 15 | BPR-MF và LightGCN chạy bằng RecBole | Tự cài bằng PyTorch (`aspectrec/cf.py`); bộ chấm chung `aspectrec/evaluate.py`; notebook `notebooks/colab_baselines.ipynb` | Giữ cách chia và cách chấm theo nhóm thống nhất cho mọi cấu hình; lấy embedding để gộp điểm; tránh lỗi tương thích |

**Bản 3.2 (11/12/2026)**

| Mục | Bản 3.1 | Bản 3.2 | Lý do |
| --- | --- | --- | --- |
| 6.3 | Khởi tạo "phân bố đều trên nút của u" [KN] | Khởi tạo tại nút người dùng u | PPR chuẩn; câu cũ có thể hiểu hai cách |
| 6, 7.2, 7.3, 8, 9 | Kế hoạch | Đã cài: `graph.py` (PPR theo lô), `stageio.py` (hồ sơ theo giai đoạn), `pipeline.py` (lưới A–E và D′, chọn tham số, bootstrap, xuất demo); một notebook `notebooks/aspectrec_pipeline.ipynb` chạy hết trên Colab/Kaggle | Nhóm chỉ cần chạy notebook; mọi hàm có test và đã chạy thử trên dữ liệu thật (trừ phần huấn luyện cần GPU) |
| 3.3 | Dựng lại hồ sơ trên train + val khi chạy test | `scripts/12_prepare_colab.py` chạy Opinion Mining thêm cho 32.792 review validation và đóng gói hồ sơ của cả hai giai đoạn | Đúng giao thức mục 3.3; có kiểm tra rò rỉ theo mốc thời gian |

**Bản 3.3 (12/12/2026)**

| Mục | Bản 3.2 | Bản 3.3 | Lý do |
| --- | --- | --- | --- |
| 10.3 | Bảng 2 trống | Điền Bảng 2, bảng bootstrap, Bảng 3 (mức trùng với Popularity) từ lần chạy Kaggle ngày 12/12/2026 | Chạy xong toàn bộ pipeline trên GPU T4, 68 phút; chạy hai lần cho cùng kết quả |
| 10.4 | Chưa có | Kết luận từng giả thuyết H1–H6, đánh đổi theo β, so với ngưỡng mục tiêu | Trả lời RQ1–RQ3 |
| 8.4 | Chưa có công cụ | `scripts/13_explanations.py` tạo file chấm cho hai người và tính tỷ lệ đúng, kappa | Hoàn tất đánh giá lời giải thích |
| 9 | Demo dùng dữ liệu giả | `artifacts/demo/` chứa dữ liệu thật của 300 người dùng (test), 8 mô hình | Demo hiển thị gợi ý thật |
| 10.4 | Lời giải thích chờ chấm | 71,7% đúng cả hai tiêu chí, kappa 0,75 | Hai người đã chấm 30 gợi ý |
| 10.4 (H4) | Cặp chọn theo nhóm thưa chưa có bootstrap | Thêm kết quả `notebooks/aspectrec_bo_sung.ipynb`: E\* và B\* (β = 1) hơn A có ý nghĩa ở nhóm thưa, B\* tốt nhất; ghi rõ là phân tích sau khi xem test | Chốt H4 |
