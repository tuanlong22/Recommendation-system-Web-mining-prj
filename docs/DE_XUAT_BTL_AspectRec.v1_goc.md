# Đề xuất bài tập lớn: Gợi ý sản phẩm theo khía cạnh cho sản phẩm thưa tương tác

**Tên tiếng Anh:** Aspect-aware Hybrid Recommendation for Sparse E-commerce Items
**Môn học:** Khai phá web (Web Mining) — Capstone project
**Chủ đề môn áp dụng:** Recommendation Systems, Opinion Mining, Link Analysis
**Thời gian:** 2 tuần (14 ngày)
**Dữ liệu:** Amazon Reviews 2023 — danh mục Cell Phones and Accessories
**Nhóm:** 4 người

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

Câu hỏi trung tâm: **tín hiệu ý kiến và tín hiệu đồ thị có giúp xếp hạng tốt hơn cho sản phẩm có 1–5 tương tác trong tập train không, so với chỉ dùng LightGCN?**

**Quyết định thiết kế quan trọng [KN]:**

- Chỉ có hai mô hình phải huấn luyện là BPR-MF và LightGCN, đều dùng thư viện có sẵn (RecBole).
- Opinion Mining dùng phương pháp từ điển, không dùng LLM và không fine-tune, nên chạy được trên toàn bộ review bằng CPU trong vài phút.
- PPR và điểm khớp khía cạnh là thuật toán, không cần huấn luyện.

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
- **RQ3:** Tín hiệu khía cạnh trích bằng từ điển có mang thêm thông tin ngoài CF và đồ thị không?
- **RQ4:** Phương pháp từ điển trích khía cạnh và cảm xúc chính xác đến đâu, và lỗi thường gặp là gì?

---

## 3. Dữ liệu và tiền xử lý

### 3.1. Nguồn dữ liệu

| Nguồn | Dùng cho | Ghi chú |
| --- | --- | --- |
| Amazon Reviews 2023, Cell_Phones_and_Accessories, file review | Tương tác, review, timestamp | Trường: user_id, parent_asin, rating, title, text, timestamp, helpful_vote, verified_purchase |
| Amazon Reviews 2023, Cell_Phones_and_Accessories, file meta | Tên sản phẩm cho demo | Chỉ dùng title và ảnh để hiển thị, không dùng làm đặc trưng |
| Opinion Lexicon của Hu & Liu (2004) | Xác định cảm xúc | Khoảng 6.800 từ dương và âm, dành cho review sản phẩm |
| Bộ review gán nhãn của Hu & Liu (5 sản phẩm điện tử, có 1 điện thoại) | Tập gold có sẵn cho Opinion Mining | Nhãn dạng `feature[+2]`, cần ánh xạ về taxonomy của nhóm |

### 3.2. Các bước tiền xử lý

1. **Làm sạch:** bỏ bản ghi thiếu user_id, parent_asin hoặc timestamp. Với mỗi cặp (người dùng, sản phẩm) chỉ giữ lần tương tác sớm nhất. Dùng `parent_asin` làm ID sản phẩm để gộp các biến thể màu và dung lượng.
2. **Cắt cửa sổ thời gian:** chỉ lấy khoảng 18 tháng cuối của dữ liệu **[KN]**, để dữ liệu nhỏ và sát hiện tại.
3. **Lọc phía người dùng:** giữ người dùng có ít nhất 5 tương tác trong cửa sổ. **Không lọc phía sản phẩm.** Lọc 5-core cả hai phía sẽ xóa đúng nhóm sản phẩm thưa cần nghiên cứu.
4. **Lấy mẫu:** chọn ngẫu nhiên khoảng 10.000–15.000 người dùng với seed cố định **[GĐ]**, giữ toàn bộ tương tác của họ.
5. **Kiểm tra dữ liệu (ngày 1):** báo cáo số người dùng, số sản phẩm, số tương tác, độ thưa, phân bố số tương tác theo sản phẩm và độ dài review.

### 3.3. Chia theo thời gian

Sắp xếp toàn bộ tương tác theo timestamp và lấy hai mốc phân vị:

- 80% sớm nhất → **train**
- 10% tiếp theo → **validation** (chọn siêu tham số và trọng số gộp)
- 10% cuối → **test** (chỉ chạy một lần khi đã chốt cấu hình)

Khi đánh giá trên test, mô hình được huấn luyện lại trên train + validation **[KN]**. Hồ sơ khía cạnh và đồ thị cũng dựng lại trên train + validation. Nhóm độ thưa của sản phẩm được tính lại tương ứng.

**Người dùng được đánh giá:** chỉ những người có ít nhất 1 tương tác trước mốc chia. Người dùng hoàn toàn mới không thuộc phạm vi đề tài; báo cáo số lượng của họ.

### 3.4. Nhóm độ thưa của sản phẩm

Đếm số tương tác của mỗi sản phẩm **chỉ trong train**:

| Nhóm | Định nghĩa | Vai trò trong báo cáo |
| --- | --- | --- |
| Thưa | 1–5 tương tác | **Nhóm đánh giá chính** |
| Dày | > 5 tương tác | Đối chứng |
| Chưa xuất hiện | 0 tương tác | Chỉ báo cáo số lượng. Mọi thành phần đều cho điểm 0 với nhóm này, nên đây là giới hạn của đề tài, không phải kết quả |

### 3.5. Quy tắc chống rò rỉ dữ liệu

- Hồ sơ khía cạnh, đồ thị, độ phổ biến và các nhóm độ thưa chỉ dùng dữ liệu trước mốc chia.
- Review của tương tác trong validation và test không được dùng ở bất kỳ đâu, vì bản thân việc có review đã cho biết người dùng mua sản phẩm đó.
- Trọng số gộp chọn trên validation, không chọn trên test.
- Có test tự động kiểm tra: mọi timestamp dùng để dựng đặc trưng phải nhỏ hơn mốc chia.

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

8 khía cạnh, phù hợp với cả điện thoại lẫn phụ kiện:

| Khía cạnh | Ví dụ từ khóa gốc |
| --- | --- |
| Battery | battery, charge, charging, lasts, power, mah |
| Camera | camera, photo, picture, lens, video, selfie |
| Display | screen, display, brightness, resolution, touch |
| Performance | speed, fast, slow, lag, performance, processor, app |
| Price / Value | price, value, money, cost, cheap, worth, expensive |
| Design | design, look, color, size, weight, feel, slim |
| Durability | durable, sturdy, quality, broke, cracked, scratch, lasted |
| Compatibility / Fit | fit, fits, compatible, case, port, cable, connect |

Không dùng khía cạnh "Other" khi dựng hồ sơ, vì nó không mang tín hiệu sở thích.

### 4.3. Các bước xử lý

**Bước 1 — Tiền xử lý văn bản.** Ghép title + text của review, tách câu, chuyển chữ thường, tách từ và gắn nhãn từ loại bằng spaCy (`en_core_web_sm`). Mỗi câu lại được tách thành mệnh đề tại các từ nối đối lập ("but", "however", "although", "though"). Làm vậy để câu "pin tốt nhưng camera tệ" không bị trộn cảm xúc giữa hai khía cạnh.

**Bước 2 — Mở rộng từ điển khía cạnh theo kiểu Hu & Liu (frequent features).**
1. Đếm tần suất các danh từ và cụm danh từ trong review train.
2. Lấy khoảng 300 cụm phổ biến nhất. Một người gán tay mỗi cụm vào một trong 8 khía cạnh hoặc bỏ qua (khoảng 2–3 giờ).
3. Gộp với từ khóa gốc thành từ điển khía cạnh cuối cùng. Ghi lại phiên bản để tái lập.

**Bước 3 — Phát hiện khía cạnh.** Trong mỗi mệnh đề, khớp từ điển khía cạnh (khớp theo lemma, ưu tiên cụm dài như "battery life" trước "battery"). Mỗi lần khớp là một lần nhắc khía cạnh.

**Bước 4 — Gán cảm xúc cho từng lần nhắc.**
- Tìm từ cảm xúc trong Opinion Lexicon nằm cùng mệnh đề, trong cửa sổ ±5 từ quanh từ khía cạnh.
- **Phủ định:** nếu một trong các từ "not, no, never, n't, hardly, barely, without" đứng trong 3 từ trước từ cảm xúc thì đảo dấu.
- **Điểm theo khoảng cách** (Ding, Liu & Yu 2008): điểm = tổng các (±1 / khoảng cách từ). Điểm > 0 là positive, < 0 là negative, = 0 (có nhắc nhưng không có từ cảm xúc) là neutral.
- **Bổ sung từ điển theo miền [KN]:** thêm khoảng 30–50 từ mà từ điển chung bỏ sót, như "lasts", "drains", "died", "cracked", "loose", "snug". Ghi riêng thành file để báo cáo.
- **Từ phụ thuộc ngữ cảnh:** một số luật nhỏ, ví dụ "long" + battery là dương, "long" + charging là âm. Chỉ thêm luật sau khi phân tích lỗi trên tập dev.

**Bước 5 — Gộp ở mức review.** Nếu một khía cạnh được nhắc nhiều lần trong cùng review, cộng điểm lại. Câu bằng chứng là câu có trị tuyệt đối điểm lớn nhất.

**Bước 6 — Chạy trên toàn bộ review train.** Ghi ra `review_aspects.parquet` với các cột review_id, user_id, item_id, timestamp, aspect, polarity, score, evidence.

### 4.4. Đánh giá chất lượng Opinion Mining

| Tập gold | Kích thước | Dùng để |
| --- | --- | --- |
| Review điện thoại của Hu & Liu, ánh xạ nhãn feature về 8 khía cạnh | Theo bộ dữ liệu gốc | Đánh giá trên dữ liệu đã có nhãn chuẩn; ánh xạ nhãn mất khoảng nửa ngày |
| Review của nhóm, lấy từ train Amazon 2023 | 100 review: dev 30 + test 70; 2 người cùng gán 50 review | Đánh giá đúng trên dữ liệu của đề tài; tính Cohen's kappa |

Tập dev 30 review dùng để sửa từ điển và luật. **Tập test chỉ chạy một lần** sau khi chốt.

Chỉ số:
- Phát hiện khía cạnh: Precision, Recall, F1 (mức review × khía cạnh).
- Bộ (khía cạnh, cảm xúc): Precision, Recall, F1.
- Cảm xúc trên các khía cạnh phát hiện đúng: macro-F1 trên 3 lớp.
- Độ phủ: tỷ lệ review có ít nhất một khía cạnh; tỷ lệ người dùng và sản phẩm có hồ sơ khía cạnh.

**Phân tích lỗi:** chọn 50 lỗi, chia theo loại: khía cạnh ẩn ("dies by noon" là nói về pin nhưng không có từ khóa), mỉa mai, so sánh với sản phẩm khác, từ phụ thuộc ngữ cảnh, lỗi phủ định, review nói về người bán thay vì sản phẩm.

**So sánh tùy chọn:** thay Bước 4 bằng một mô hình ABSA có sẵn trên Hugging Face và so trên cùng tập gold. Chỉ làm khi phần chính đã xong.

---

## 5. Hồ sơ khía cạnh và điểm khớp

### 5.1. Hồ sơ người dùng = mức quan tâm (không phải cảm xúc)

Người hay chê camera là người **quan tâm** camera. Vì vậy hồ sơ người dùng đo tần suất nhắc khía cạnh, không phân biệt khen hay chê:

```latex
w_u(a) = \frac{\text{tf}_u(a) \cdot \text{idf}(a)}{\sum_{a'} \text{tf}_u(a') \cdot \text{idf}(a')}, \quad \text{tf}_u(a) = \frac{\#\text{review của } u \text{ nhắc } a}{\#\text{review của } u}, \quad \text{idf}(a) = \log\frac{N_{\text{user}}}{\#\text{user nhắc } a}
```

Hệ số idf làm giảm trọng số của khía cạnh mà ai cũng nhắc (ví dụ Price), để khía cạnh đặc trưng của từng người nổi lên.

### 5.2. Hồ sơ sản phẩm = cảm xúc có làm mượt

```latex
s_i(a) = \frac{n^{+}_i(a) - n^{-}_i(a)}{n^{+}_i(a) + n^{-}_i(a) + n^{0}_i(a) + k}, \quad k = 3
```

Hằng số k kéo điểm của sản phẩm ít review về 0, để sản phẩm chỉ có 1 review khen không bị coi là hoàn hảo. Giá trị nằm trong khoảng (−1, 1).

### 5.3. Điểm khớp khía cạnh

```latex
S_{\text{Aspect}}(u, i) = \sum_{a} w_u(a) \cdot s_i(a)
```

Sản phẩm được khen ở đúng khía cạnh người dùng quan tâm thì điểm cao; bị chê ở khía cạnh đó thì điểm âm.

**Thiếu hồ sơ:** nếu người dùng hoặc sản phẩm không có hồ sơ thì S_Aspect = 0 (trung tính), không coi là âm. Báo cáo tỷ lệ cặp bị thiếu, tách riêng cho nhóm thưa và nhóm dày.

Tính cho mọi cặp bằng một phép nhân ma trận: W (người dùng × 8) nhân Sᵀ (8 × sản phẩm).

---

## 6. Link Analysis: đồ thị dị thể và Personalized PageRank

### 6.1. Cấu trúc đồ thị

| Loại cạnh | Trọng số | Ghi chú |
| --- | --- | --- |
| Người dùng – Sản phẩm | 1 cho mỗi tương tác trong train | Vô hướng |
| Người dùng – Khía cạnh | Số review của người dùng có nhắc khía cạnh | Không âm |
| Sản phẩm – Khía cạnh | **Chỉ số lần được khen** (n⁺) | PageRank không nhận trọng số âm; ý kiến chê đã được dùng trong S_Aspect |

Không thêm cạnh bought_together hay cạnh nội dung **[KN]**.

### 6.2. Xử lý nút hub

Chỉ có 8 nút khía cạnh, mỗi nút nối với hàng nghìn nút khác. Nếu để nguyên, PPR sẽ dồn điểm qua các nút này về sản phẩm phổ biến. Cách xử lý:

- Nhân trọng số mọi cạnh tới nút khía cạnh với một hệ số λ ∈ {0; 0,1; 0,3; 0,5}, chọn trên validation. Riêng λ = 0 nghĩa là PPR chỉ chạy trên đồ thị người dùng–sản phẩm, đây cũng là một dòng ablation.
- Chuẩn hóa theo hàng (ma trận chuyển ngẫu nhiên).
- Báo cáo mức trùng giữa top-20 của PPR và top-20 của Popularity, để thấy PPR có bị kéo về sản phẩm phổ biến không.

### 6.3. Tính PPR

- Vector khởi tạo của người dùng u: phân bố đều trên nút của u **[KN]**.
- Xác suất quay lại điểm khởi tạo là 0,15; chạy power iteration 20–30 vòng hoặc tới khi hội tụ.
- **Tính theo lô:** gom 1.000 người dùng thành một ma trận khởi tạo rồi nhân ma trận thưa bằng scipy. Toàn bộ chỉ mất vài phút, so với hàng giờ nếu chạy NetworkX cho từng người.
- Lấy điểm PPR của các nút sản phẩm, loại sản phẩm người dùng đã tương tác trong train.

---

## 7. Mô hình gợi ý

### 7.1. Baseline

| ID | Mô hình | Cài đặt |
| --- | --- | --- |
| B1 | Popularity | Số tương tác trong train, cùng một danh sách cho mọi người dùng |
| B2 | BPR-MF | RecBole, embedding 64, early stopping theo NDCG@10 trên validation |
| B3 | LightGCN | RecBole, embedding 64, thử 2 và 3 lớp lan truyền, early stopping như trên. **Baseline mạnh** |

Hạn chế tinh chỉnh: tối đa khoảng 6 cấu hình cho mỗi mô hình.

### 7.2. Hệ thống lai

```latex
\text{Score}(u, i) = z\big(S_{\text{LightGCN}}(u,i)\big) + \beta \cdot z\big(S_{\text{PPR}}(u,i)\big) + \gamma \cdot z\big(S_{\text{Aspect}}(u,i)\big)
```

- z(·) là chuẩn hóa z-score theo từng người dùng trên toàn bộ sản phẩm, để ba thành phần cùng thang đo.
- β, γ ∈ {0; 0,1; 0,3; 0,5; 1}, kết hợp với λ ở mục 6.2. Chọn bộ có NDCG@10 cao nhất trên validation.
- Toàn bộ điểm là ma trận người dùng × sản phẩm, nên xếp hạng được trên toàn bộ sản phẩm, không cần bước sinh ứng viên.

### 7.3. Các cấu hình so sánh (ablation)

| ID | Cấu hình | Trả lời |
| --- | --- | --- |
| A | LightGCN | Mốc CF (RQ1) |
| B | LightGCN + PPR (λ = 0, chỉ đồ thị người dùng–sản phẩm) | PPR thuần đóng góp gì (RQ2) |
| C | LightGCN + PPR (có nút khía cạnh) | Đường đi qua khía cạnh đóng góp gì (RQ2, RQ3) |
| D | LightGCN + Aspect | Điểm khớp khía cạnh đóng góp gì khi không có PPR (RQ3) |
| E | LightGCN + PPR (có nút khía cạnh) + Aspect | **Hệ thống đề xuất** |

Popularity và BPR-MF được báo cáo kèm làm mốc tham chiếu.

---

## 8. Giao thức đánh giá

### 8.1. Chỉ số

Recall@10, Recall@20 và NDCG@10, xếp hạng trên toàn bộ sản phẩm có trong train và loại sản phẩm người dùng đã tương tác.

### 8.2. Chỉ số theo nhóm sản phẩm

Xếp hạng luôn trên **toàn bộ** sản phẩm. Khi tính cho nhóm g, chỉ giới hạn tập đáp án đúng vào sản phẩm thuộc nhóm g:

```latex
\text{Recall}_g@K = \frac{1}{|U_g|}\sum_{u \in U_g} \frac{|\text{top-}K(u) \cap T_g(u)|}{|T_g(u)|}
```

Trong đó T_g(u) là các sản phẩm thuộc nhóm g mà u tương tác ở test, U_g là những người dùng có T_g(u) khác rỗng. NDCG_g@10 tính tương tự. Báo cáo kèm |U_g| và tổng số tương tác của mỗi nhóm.

### 8.3. Kiểm định

Bootstrap theo người dùng: 1.000 lần lấy mẫu lặp, tính khoảng tin cậy 95% cho ΔNDCG@10 giữa E và A, chạy riêng cho nhóm thưa và cho toàn bộ.

### 8.4. Đánh giá lời giải thích

Hai người chấm 30 gợi ý của hệ thống E. Mỗi gợi ý kiểm tra hai câu: câu bằng chứng có thật sự nói tốt về khía cạnh được nêu không, và khía cạnh đó có đúng là điều người dùng từng nhắc tới không. Báo cáo tỷ lệ đúng.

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
| H1 | Mọi baseline CF đều kém hẳn trên nhóm thưa so với nhóm dày | NDCG_thưa thấp hơn rõ NDCG_dày ở cả B1–B3 | Nếu không chênh: định nghĩa nhóm hoặc số mẫu có vấn đề |
| H2 | PPR thuần (B) chỉ cải thiện ít so với LightGCN, vì cả hai cùng lan truyền trên đồ thị người dùng–sản phẩm | ΔNDCG của B so với A nhỏ, khoảng tin cậy có thể chứa 0 | Mức trùng top-20 giữa PPR và LightGCN |
| H3 | Nút khía cạnh (C) và điểm khớp khía cạnh (D) giúp nhóm thưa nhiều hơn nhóm dày | ΔNDCG_thưa > ΔNDCG_dày | Độ phủ hồ sơ của nhóm thưa; nếu quá thấp thì tín hiệu không có cơ hội tác động |
| H4 | Hệ thống E tốt nhất trên nhóm thưa, ngang LightGCN trên nhóm dày | ΔNDCG_thưa(E − A) > 0 với khoảng tin cậy 95% không chứa 0 | Bảng ablation C, D để xem thành phần nào gây giảm |
| H5 | Phương pháp từ điển có precision phát hiện khía cạnh cao hơn recall | P > R trên tập gold | Phân tích lỗi khía cạnh ẩn |

### 10.2. Ngưỡng mục tiêu [KN]

Các ngưỡng dưới đây là mục tiêu, không phải dự đoán:

| Mục tiêu | Ngưỡng |
| --- | --- |
| F1 phát hiện khía cạnh trên tập test của nhóm | ≥ 0,6. Nếu thấp hơn, chỉ giữ các khía cạnh có precision ≥ 0,7 khi dựng hồ sơ |
| Độ phủ hồ sơ sản phẩm trong nhóm thưa | Báo cáo con số; dưới 30% thì nêu là giới hạn chính |
| ΔNDCG@10 nhóm thưa (E so với A) | > 0, khoảng tin cậy 95% không chứa 0 |
| Lời giải thích đúng (mục 8.4) | ≥ 70% |
| Demo | Mỗi thao tác < 1 giây |

### 10.3. Bảng kết quả sẽ có trong báo cáo

**Bảng 1 — Chất lượng Opinion Mining:**

| Tập gold | P khía cạnh | R khía cạnh | F1 khía cạnh | F1 bộ (khía cạnh, cảm xúc) | Macro-F1 cảm xúc |
| --- | --- | --- | --- | --- | --- |
| Hu & Liu (điện thoại) | | | | | |
| Nhóm tự gán (test 70) | | | | | |

**Bảng 2 — Gợi ý theo nhóm (NDCG@10 / Recall@20):**

| Mô hình | Toàn bộ | Thưa (1–5) | Dày (> 5) |
| --- | --- | --- | --- |
| Popularity | | | |
| BPR-MF | | | |
| A — LightGCN | | | |
| B — + PPR (λ = 0) | | | |
| C — + PPR (có khía cạnh) | | | |
| D — + Aspect | | | |
| E — Đề xuất | | | |

**Bảng 3:** độ phủ hồ sơ và mức trùng top-20 giữa các thành phần.
**Hình:** ΔNDCG kèm khoảng tin cậy theo nhóm; phân bố số tương tác của sản phẩm; ví dụ lời giải thích.

---

## 11. Kế hoạch 14 ngày

Ngày 1 cả nhóm chốt **schema các file trung gian**: `interactions_{train,val,test}.parquet`, `review_aspects.parquet`, `user_profile.parquet`, `item_profile.parquet`, `scores_{model}.parquet`. Từ đó mỗi người làm song song trên schema chung.

| Ngày | TV1 — Dữ liệu và đánh giá | TV2 — Opinion Mining | TV3 — Gợi ý (Long) | TV4 — Đồ thị, tích hợp, demo |
| --- | --- | --- | --- | --- |
| 1 | Tải dữ liệu, báo cáo kiểm tra dữ liệu | Taxonomy, tải từ điển và bộ Hu & Liu | Cài RecBole, chạy thử trên dữ liệu mẫu | Chốt schema, khung repo |
| 2 | Làm sạch, lọc, lấy mẫu, chia theo thời gian | Tiền xử lý spaCy, đếm danh từ phổ biến | Popularity, BPR-MF | Khung Streamlit với dữ liệu giả |
| 3 | Script metric và chỉ số theo nhóm, test chống rò rỉ | Gán tay danh từ phổ biến; Bước 3–4 bản đầu | LightGCN | Code dựng đồ thị |
| 4 | Bảng baseline trên validation | Gán gold 100 review (cùng TV1 gán 50 review chung) | Tinh chỉnh LightGCN (≤ 6 cấu hình) | PPR theo lô trên đồ thị người dùng–sản phẩm |
| 5 | Kappa; ánh xạ nhãn Hu & Liu | Sửa luật trên dev; chạy trên toàn bộ review train | Xuất điểm LightGCN ra parquet | Kiểm tra tốc độ PPR |
| 6 | Kiểm tra độ phủ | Hồ sơ người dùng và sản phẩm, S_Aspect | Code gộp điểm, z-score | Thêm nút khía cạnh, chạy PPR với từng giá trị λ |
| **7** | **Mốc nội bộ: đủ 3 thành phần điểm trên validation** | | | |
| 8 | Grid search β, γ, λ | Đánh giá trên tập test gold (Bảng 1) | Grid search (cùng TV1) | Demo đọc dữ liệu thật |
| 9 | Huấn luyện lại trên train + val, chạy test | Phân tích lỗi Opinion Mining | Chạy A–E trên test | Sinh lời giải thích |
| 10 | Bảng 2, bootstrap | Viết mục Opinion Mining | Phân tích độ trùng, ablation | Tab Opinion Mining trong demo |
| 11 | Hình, kiểm tra tái lập | Chấm lời giải thích (cùng TV4) | Phân tích lỗi gợi ý | Chấm lời giải thích, hoàn thiện demo |
| 12–13 | Ghép báo cáo | Slide phần mình | Slide phần mình | Slide demo, quay video dự phòng |
| 14 | Tổng duyệt thuyết trình | | | |

**Đường cắt nếu trễ** (theo thứ tự): bỏ tab Opinion Mining trong demo → bỏ tập gold Hu & Liu, chỉ giữ gold của nhóm → bỏ cấu hình D → giảm grid search. **Không cắt:** LightGCN, PPR, S_Aspect, Bảng 2 theo nhóm, chống rò rỉ dữ liệu.

---

## 12. Rủi ro và cách xử lý

| Rủi ro | Ảnh hưởng | Cách xử lý |
| --- | --- | --- |
| Dữ liệu quá lớn | Trễ ngày 1–3 | Cửa sổ 18 tháng và lấy mẫu người dùng; có thể giảm còn 10.000 |
| Nhóm thưa có quá ít mẫu test | Khoảng tin cậy rộng, khó kết luận | Báo cáo số mẫu; nếu cần thì nới nhóm thành 1–10 tương tác |
| Từ điển bỏ sót khía cạnh ẩn | Recall thấp, độ phủ thấp | Mở rộng bằng danh từ phổ biến; báo cáo trung thực như giới hạn |
| Sản phẩm thưa có ít review | Thiếu hồ sơ sản phẩm | Fallback = 0, báo cáo độ phủ theo nhóm |
| PPR bị kéo về sản phẩm phổ biến | Không giúp nhóm thưa | Hệ số λ, chuẩn hóa, báo cáo mức trùng với Popularity |
| Không cải thiện | Giả thuyết H4 bị bác bỏ | Vẫn hợp lệ: dùng ablation và độ phủ để giải thích |
| Tích hợp trễ | Demo không kịp | Schema chốt ngày 1, demo dùng dữ liệu giả từ ngày 2 |

---

## 13. Giới hạn

- Phương pháp từ điển không bắt được khía cạnh ẩn, mỉa mai và ý kiến phụ thuộc ngữ cảnh.
- Sản phẩm 0 tương tác không thể được gợi ý vì không có tín hiệu nội dung.
- PPR và LightGCN dùng chung cạnh người dùng–sản phẩm nên tín hiệu có phần trùng nhau.
- Kết quả trên một danh mục Amazon chưa chắc tổng quát sang danh mục khác.

---

## 14. Sản phẩm bàn giao

1. Repo mã nguồn có README, seed cố định, test chống rò rỉ.
2. Từ điển khía cạnh, từ điển bổ sung theo miền, tập luật, guideline gán nhãn.
3. Tập gold 100 review và ánh xạ nhãn Hu & Liu.
4. Các file parquet: review_aspects, hồ sơ người dùng, hồ sơ sản phẩm, điểm của từng mô hình.
5. Bảng 1–3 và các hình.
6. Demo Streamlit.
7. Báo cáo đủ 6 phần: Bài toán, Motivation, Baseline, Đề xuất, Đánh giá, Demo; cùng slide.

---

## 15. Tài liệu tham khảo

- Hou, Y. et al. (2024). *Bridging Language and Items for Retrieval and Recommendation* — Amazon Reviews 2023. https://amazon-reviews-2023.github.io
- Hu, M., & Liu, B. (2004). Mining and summarizing customer reviews. *KDD 2004.* Từ điển và dữ liệu: https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html
- Ding, X., Liu, B., & Yu, P. S. (2008). A holistic lexicon-based approach to opinion mining. *WSDM 2008.*
- Rendle, S. et al. (2009). BPR: Bayesian personalized ranking from implicit feedback. *UAI 2009.*
- He, X. et al. (2020). LightGCN: Simplifying and powering graph convolution network for recommendation. *SIGIR 2020.*
- Haveliwala, T. H. (2002). Topic-sensitive PageRank. *WWW 2002.*
- RecBole: https://github.com/RUCAIBox/RecBole


## Kiến trúc mô hình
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