# 4. Phương pháp đề xuất

> Bản nháp, viết ngày 12/12/2026 từ đề xuất bản 3.3. Số liệu Opinion Mining là của luật v3 đã chốt; độ phủ hồ sơ được tính lại trên giai đoạn validation cùng ngày.

## 4.1. Tổng quan

Hệ thống gộp ba nguồn tín hiệu. Mỗi nguồn ứng với một chủ đề của môn học:

```
                  Review train (văn bản)
                          │
                          ▼
          ┌───────────────────────────────┐
          │ OPINION MINING (Hu & Liu)     │  chạy một lần
          │ → (khía cạnh, cảm xúc, câu)   │
          │ → hồ sơ người dùng w_u(a)     │
          │ → hồ sơ sản phẩm s_i(a)       │
          └───────┬───────────────┬───────┘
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
     Top-10 + lời giải thích (câu bằng chứng từ Opinion Mining)
```

Chỉ LightGCN phải huấn luyện. Opinion Mining, PPR và điểm khớp khía cạnh đều là thuật toán, không cần học tham số.

## 4.2. Opinion Mining dựa trên từ điển

### 4.2.1. Mục tiêu và đầu ra

Opinion Mining được sử dụng để khai thác ý kiến trong review theo từng khía cạnh sản phẩm. Khác với phân tích cảm xúc ở cấp độ toàn review, phương pháp xác định khía cạnh được đề cập, cực tính cảm xúc và câu bằng chứng tương ứng.

Phần này đi theo hướng khai phá ý kiến theo đặc trưng của Hu & Liu (2004). Cảm xúc được tính theo khoảng cách từ, theo Ding, Liu & Yu (2008). Đề tài không dùng mô hình học sâu hay LLM, nên chạy được trên toàn bộ 262 nghìn review train bằng CPU trong khoảng một phút.

Với mỗi review, phương pháp trả về danh sách bộ ba (khía cạnh, cảm xúc, câu bằng chứng). Ví dụ, review "The battery easily lasts two days, but the camera is not great in low light" cho ra (pin, dương, "The battery easily lasts two days") và (camera, âm, "but the camera is not great in low light"). Review không nhắc khía cạnh nào thì trả về danh sách rỗng. "Trung tính" chỉ dùng khi có nhắc khía cạnh mà không có từ cảm xúc. Cảm xúc chỉ dựa vào nội dung review, không suy ra từ số sao.

### 4.2.2. Taxonomy và từ điển 

Hệ thống sử dụng taxonomy gồm 11 khía cạnh, hợp với cả điện thoại lẫn phụ kiện:

| Khía cạnh | Một số từ khóa |
| --- | --- |
| Pin | battery, battery life, charge, charging, lasts, mah, power bank |
| Camera | camera, photo, picture, lens, video, selfie |
| Màn hình | screen, display, brightness, resolution, touch |
| Hiệu năng | speed, fast, slow, lag, performance, processor, app |
| Giá / giá trị | price, priced, value, money, cost, cheap, worth, expensive |
| Thiết kế | design, look, color, size, weight, feel, slim |
| Độ bền | durable, sturdy, quality, broke, cracked, scratch, lasted |
| Tương thích / vừa vặn | fit, fits, compatible, port, cable, connect |
| Lắp đặt | install, apply, bubble, align, instructions, setup |
| Bảo vệ | protect, protection, protective, drop, shockproof |
| Độ bám / giữ | grip, magnet, magnetic, suction, adhesive, hold |

Ba khía cạnh cuối được thêm sau khi đếm các cụm danh từ phổ biến trong review: danh mục có rất nhiều ốp lưng, miếng dán và giá đỡ. Một số từ bị loại vì thực ra là tên sản phẩm, không phải khía cạnh. Ví dụ "case" (ốp lưng) chiếm 17,8% số lần khớp ban đầu, còn "screen protector" có mặt trong 6,7% review và trước đó bị tính nhầm vào Màn hình.

### 4.2.3. Quy trình khai phá ý kiến
Phương pháp dựa trên Opinion Lexicon của Hu và Liu (2004), kết hợp từ điển khía cạnh và các luật theo miền. Quy trình gồm:
1. **Tiền xử lý.** Ghép tiêu đề và nội dung, bỏ HTML, tách câu, rồi tách mỗi câu thành mệnh đề tại các từ nối đối lập ("but", "however", "although"), để "pin tốt nhưng camera tệ" không bị trộn cảm xúc.
2. **Mở rộng từ điển khía cạnh theo kiểu Hu & Liu.** Đếm các cụm danh từ phổ biến trong review train, lấy 350 cụm đứng đầu rồi gán tay mỗi cụm vào một khía cạnh hoặc bỏ qua. Chỉ giữ những cụm không làm F1 trên tập dev giảm.
3. **Phát hiện khía cạnh.** Khớp từ điển trong từng mệnh đề, ưu tiên cụm dài ("battery life" trước "battery"). Bỏ các mệnh đề nói về giao hàng hoặc người bán ("fast shipping" không phải Hiệu năng), và bỏ các cụm là tên sản phẩm.
4. **Gán cảm xúc.** Tìm từ cảm xúc của Opinion Lexicon trong cửa sổ ±5 từ quanh từ khía cạnh, trong cùng mệnh đề. Điểm bằng tổng ±1/khoảng cách. Phủ định ("not", "n't", "never"… cách tối đa 4 từ) làm đảo dấu. Nhóm bổ sung thêm vài chục từ theo miền mà từ điển chung bỏ sót ("lasts", "drains", "snug", "survived"…) và một số luật ngữ cảnh. Ví dụ, "fits" dùng như động từ là khen ("fits my phone"); "broke easily" là chê dù "easily" là từ dương; "high quality" là khen, "high price" là chê.
5. **Gộp ở mức review.** Cộng điểm các lần nhắc cùng khía cạnh. Câu bằng chứng là câu có trị tuyệt đối điểm lớn nhất.

Mọi luật mới chỉ được thêm sau khi phân tích lỗi trên tập dev, và phải mang tính tổng quát, không viết riêng cho một câu.

### 4.2.4. Thiết kế đánh giá (RQ4)

Nhóm tự gán nhãn 100 review lấy từ train: 20 review cho mỗi mức sao, dài 10–150 từ, chia thành dev 30 và test 70. Hai người gán chung 50 review, đạt kappa 0,83 cho việc phát hiện khía cạnh. Tập test chỉ chấm một lần, sau khi đã chốt luật v3.

**Bảng 1. Chất lượng Opinion Mining**

| Tập gold | Precision khía cạnh | Recall khía cạnh | F1 khía cạnh | F1 bộ (khía cạnh, cảm xúc) | Macro-F1 cảm xúc |
| --- | --- | --- | --- | --- | --- |
| Nhóm tự gán, dev 30, luật v2.2 (trước khi sửa theo dev) | 0,65 | 0,62 | 0,64 | 0,37 | 0,46 (3 lớp) |
| Nhóm tự gán, dev 30, luật v3 (đã sửa theo dev, lạc quan) | 0,72 | 0,69 | 0,70 | 0,46 | 0,50 (3 lớp) |
| **Nhóm tự gán, test 70, luật v3 (chạy một lần)** | **0,61** | **0,70** | **0,65** | **0,39** | **0,45** (3 lớp) |
| Hu & Liu, Nokia 6610 (chỉ nhãn ánh xạ được, 33%) | 0,61 | 0,65 | 0,63 | 0,59 | 0,87 (2 lớp) |

F1 phát hiện khía cạnh trên test đạt 0,65, vượt mục tiêu 0,6. Precision thấp hơn recall, nên giả thuyết H5 bị bác bỏ. F1 của bộ (khía cạnh, cảm xúc) thấp hơn nhiều, chủ yếu vì máy trả về "trung tính" khi không tìm thấy từ cảm xúc, trong khi người gán gần như luôn chọn được chiều khen hoặc chê. Khi máy đã tìm được từ cảm xúc, chiều cảm xúc thường đúng (macro-F1 0,88 trên dev).

### 4.2.6. Phân tích lỗi và giới hạn

Phân tích 118 lỗi trên test cho thấy các vấn đề chính gồm:

| Nhóm lỗi | Số lỗi | Ví dụ / nguyên nhân |
|---|---:|---|
| Nhầm khía cạnh hoặc từ khóa chung | 50 | `fit` có thể nói về kích thước khi mang theo; `screen saver` là tên phụ kiện, không phải khía cạnh Màn hình. |
| Bỏ sót khía cạnh ẩn | 32 | Ý kiến được diễn đạt gián tiếp, không chứa từ khóa trong từ điển, như “prongs are too short”. |
| Từ cảm xúc / ngữ cảnh | 14 | Từ mang sắc thái tích cực hoặc tiêu cực nhưng không thực sự đánh giá khía cạnh đang xét. |
| Phủ định / phạm vi phủ định | 8 | Luật phủ định chưa xác định đúng phạm vi tác động. |

Các lỗi còn lại liên quan đến kỳ vọng không đạt, so sánh, khía cạnh của vật khác và mệnh đề giao hàng/người bán. Nhìn chung, phương pháp từ điển có ưu điểm dễ giải thích và chi phí xử lý thấp, nhưng phụ thuộc vào độ bao phủ của từ khóa và luật ngữ cảnh. Phương pháp còn khó xử lý cách diễn đạt gián tiếp, từ đa nghĩa và phạm vi phủ định phức tạp.

## 4.3. Hồ sơ khía cạnh và điểm khớp

**Hồ sơ người dùng đo mức quan tâm, không đo cảm xúc.** Người hay chê camera vẫn là người quan tâm camera:

```latex
w_u(a) = \frac{\text{tf}_u(a)\,\text{idf}(a)}{\sum_{a'} \text{tf}_u(a')\,\text{idf}(a')},\quad
\text{tf}_u(a) = \frac{\#\text{review của } u \text{ nhắc } a}{\#\text{review của } u},\quad
\text{idf}(a) = \log\frac{N_\text{user}}{\#\text{user nhắc } a}
```

Hệ số idf làm giảm trọng số của khía cạnh ai cũng nhắc, như Thiết kế và Vừa vặn.

**Hồ sơ sản phẩm là cảm xúc có làm mượt:**

```latex
s_i(a) = \frac{n^+_i(a) - n^-_i(a)}{n^+_i(a) + n^-_i(a) + n^0_i(a) + k},\quad k \in \{1, 3\}
```

Hằng số k kéo điểm của sản phẩm ít review về 0, để một review khen duy nhất không biến sản phẩm thành hoàn hảo.

**Điểm khớp khía cạnh** S_Aspect(u, i) = Σₐ w_u(a)·s_i(a) cao khi sản phẩm được khen đúng ở khía cạnh người dùng quan tâm, và âm khi bị chê ở đó. Nếu người dùng hoặc sản phẩm không có hồ sơ thì S_Aspect = 0. Điểm cho mọi cặp được tính bằng một phép nhân ma trận (người dùng × 11) × (11 × sản phẩm).

**Điểm chất lượng không cá nhân hóa** Q(i) = trung bình của s_i(a) trên 11 khía cạnh. Mọi người dùng nhận cùng một giá trị Q(i). Điểm này chỉ dùng cho cấu hình đối chứng D′, để tách phần "khớp sở thích" ra khỏi phần "sản phẩm được khen nhiều".

**Độ phủ (luật v3, giai đoạn validation):**
- 96,5% người dùng được chấm có hồ sơ.
- 79,1% sản phẩm thưa có hồ sơ, và 72,1% có ít nhất một s_i(a) khác 0. Ở sản phẩm dày, hai tỷ lệ này là 100% và 99,8%.
- Trong các cặp (người dùng, sản phẩm đúng), S_Aspect khác 0 ở 74,2% cặp thuộc nhóm thưa và 93,7% cặp thuộc nhóm dày.

**Kiểm tra trước khi gộp.** Trên validation, mỗi cặp đúng được ghép với một sản phẩm ngẫu nhiên cùng nhóm để đo AUC. Ở mọi phiên bản luật đã đo, Q(i) cao hơn S_Aspect ở nhóm thưa; với luật v2.3 và k = 3, hai con số là 0,656 và 0,630. Hơn nữa, khi luật được sửa cho đúng hơn (bỏ "screen protector", bỏ "camera hole"), AUC của S_Aspect lại giảm. Điều này cho thấy một phần tín hiệu của S_Aspect là **khớp loại sản phẩm**, ví dụ người hay mua miếng dán màn hình thì hồ sơ nặng về Màn hình, chứ không phải khớp ý kiến. Đây là lý do đề tài giữ cấu hình D′.

## 4.4. Đồ thị dị thể và Personalized PageRank

**Đồ thị** có ba loại nút: người dùng, sản phẩm và 11 khía cạnh. Ở giai đoạn validation, đồ thị có 120.147 nút.

| Cạnh | Trọng số |
| --- | --- |
| Người dùng – Sản phẩm | 1 cho mỗi lượt mua trong dữ liệu học |
| Người dùng – Khía cạnh | λ × số review của người dùng có nhắc khía cạnh |
| Sản phẩm – Khía cạnh | λ × số lần sản phẩm được khen ở khía cạnh (n⁺) |

Cạnh sản phẩm–khía cạnh chỉ dùng số lần khen, vì PageRank không nhận trọng số âm; ý kiến chê đã được dùng trong S_Aspect. Chỉ có 11 nút khía cạnh, mỗi nút nối với hàng chục nghìn nút khác, nên hệ số λ ∈ {0; 0,1; 0,3; 0,5} được dùng để giảm ảnh hưởng của chúng. λ = 0 nghĩa là PPR chỉ chạy trên đồ thị người dùng–sản phẩm.

**PPR** cho người dùng u bắt đầu từ nút của u, mỗi bước quay về u với xác suất 0,15, và lặp 30 vòng:

```latex
r \leftarrow 0{,}15\, e_u + 0{,}85\, A D^{-1} r
```

Điểm S_PPR(u, i) là giá trị của nút sản phẩm i trong r. Để chạy nhanh, 512 người dùng được gom thành một ma trận rồi nhân với ma trận thưa trên GPU. Cài đặt nằm ở `aspectrec/graph.py` và có test so với nghiệm giải tích trên đồ thị nhỏ.

## 4.5. Gộp điểm và các cấu hình so sánh

```latex
\text{Score}(u, i) = z\big(S_\text{LightGCN}\big) + \beta\, z\big(S_\text{PPR}\big) + \gamma\, z\big(S_\text{Aspect}\big)
```

z(·) là chuẩn hóa z-score theo từng người dùng trên toàn bộ sản phẩm, để ba thành phần cùng thang đo. Xếp hạng được tính trên toàn bộ khoảng 80 nghìn sản phẩm, không cần bước sinh ứng viên. Trọng số được chọn trên validation trong lưới β, γ ∈ {0,1; 0,3; 0,5; 1}, λ ∈ {0,1; 0,3; 0,5} và k ∈ {1, 3}. Tổng cộng có 137 tổ hợp, chấm cùng lúc trong một lần duyệt người dùng.

| ID | Cấu hình | Trả lời câu hỏi |
| --- | --- | --- |
| A | LightGCN | Mốc lọc cộng tác (RQ1) |
| B | A + PPR, λ = 0 | PPR thuần đóng góp gì (RQ2) |
| C | A + PPR có nút khía cạnh | Đường đi qua khía cạnh đóng góp gì (RQ2, RQ3) |
| D | A + S_Aspect | Điểm khớp khía cạnh đóng góp gì khi không có PPR (RQ3) |
| D′ | A + Q(i) | Đóng góp của D có phải chỉ là chất lượng chung không (RQ3) |
| **E** | A + PPR có nút khía cạnh + S_Aspect | **Hệ thống đề xuất** |

Mỗi cấu hình lấy tổ hợp có NDCG@10 toàn bộ cao nhất trên validation. Tổ hợp tốt nhất theo nhóm thưa cũng được ghi lại và báo cáo riêng.

## 4.6. Sinh lời giải thích

Với sản phẩm i được gợi ý cho người dùng u:
1. Chọn khía cạnh a* có w_u(a)·s_i(a) lớn nhất trong các khía cạnh có s_i(a) > 0.
2. Lấy câu khen có điểm cao nhất về a* trong review train của i.
3. Nếu có, lấy thêm một câu của chính u nhắc tới a* làm ngữ cảnh.
4. Điền vào mẫu cố định: *"Gợi ý vì bạn hay nhắc tới **độ bền**; người mua sản phẩm này nói: 'Very sturdy'"*.

Nếu không có khía cạnh nào thỏa điều kiện, hệ thống ghi rõ "Gợi ý dựa trên hành vi của người dùng tương tự" thay vì bịa ra lời giải thích. Trong dữ liệu demo, 92,9% gợi ý của E có lời giải thích theo khía cạnh. Riêng với sản phẩm thưa, con số này chỉ là 48,4%, vì nhiều sản phẩm thưa có quá ít review.

## 4.7. Cài đặt và tái lập

| Phần | Mã nguồn |
| --- | --- |
| Opinion Mining, hồ sơ, điểm khớp | `aspectrec/opinion.py`, `aspects.py`, `profiles.py`, `stageio.py`; `scripts/07_opinion_mining.py` |
| BPR-MF, LightGCN | `aspectrec/cf.py`; `scripts/11_train_cf.py` |
| Đồ thị, PPR | `aspectrec/graph.py` |
| Gộp điểm, chọn tham số, bootstrap, xuất demo | `aspectrec/pipeline.py`, `evaluate.py` |
| Chạy toàn bộ trên GPU | `notebooks/aspectrec_pipeline.ipynb` (Kaggle T4, 68 phút) |

Có 57 test tự động, chạy trên CI ở cả Ubuntu và Windows. Các test này kiểm tra luật Opinion Mining, bộ chấm, việc chống rò rỉ dữ liệu, PPR so với nghiệm giải tích, và phần lan truyền của LightGCN. Hai lần chạy pipeline độc lập cho ra cùng từng con số.
