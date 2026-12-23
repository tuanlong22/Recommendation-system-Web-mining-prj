# 6. Demo

> Ảnh chụp ngày 23–24/12/2026 trên dữ liệu demo thật. Số liệu mục 6.3 và trong chú thích hình tính từ `artifacts/demo/` (`recs.csv`, `items.csv`, `user_profile.csv`, `item_profile.csv`).

## 6.1. Mục đích và dữ liệu

Demo là một ứng dụng Streamlit (`demo/app.py`), chạy công khai tại **https://nhom7-web-mining.streamlit.app/**. Người xem chọn một người dùng và thấy hệ thống gợi ý gì, vì sao, và khác LightGCN ở đâu.

Demo **chỉ đọc kết quả đã tính sẵn**, không chạy mô hình. Dữ liệu trong `artifacts/demo/` xuất từ lần chạy test 1 trên Kaggle ở đợt 1:
- 300 người dùng test 1, một nửa chọn trong số người có mua sản phẩm thưa;
- top-10 của 8 cấu hình (Popularity, BPR-MF, A–E và D′), kèm đóng góp của từng thành phần;
- hồ sơ khía cạnh, lịch sử mua và câu bằng chứng từ review của dữ liệu học;
- chỉ số trên test 1 theo từng nhóm sản phẩm.

Tên và ảnh sản phẩm lấy từ metadata Amazon Reviews 2023 (`item_meta.csv`), đủ cho 3.920/3.920 sản phẩm. Metadata này **chỉ để hiển thị**, mô hình không dùng.

Khi mở, demo kiểm tra dữ liệu theo schema chung (`aspectrec/schema.py`), gồm cả hai lỗi rò rỉ: review sau mốc chia, và gợi ý lại sản phẩm đã mua.

## 6.2. Các màn hình

Demo có bốn trang, chọn ở thanh bên.

**Trang Gợi ý cho người dùng** đi theo năm bước:

1. **Chọn người dùng** ở thanh bên, có thể lọc chỉ những người có sản phẩm thưa trong top-10 của E. Trang hiện lịch sử mua kèm ảnh.
2. **Phân tích sở thích.** Ba khía cạnh có mức quan tâm w_u(a) cao nhất, kèm câu người dùng từng viết về khía cạnh đứng đầu.
3. **Recommendation.** Ba thành phần LightGCN, PPR (β) và khớp khía cạnh (γ), cùng công thức gộp điểm.
4. **Top-10.** Mười thẻ sản phẩm của E, mỗi thẻ có ảnh, tên, nhãn nhóm ("Ít tương tác" là thưa, "Phổ biến" là dày), điểm gộp và đóng góp của từng thành phần.
5. **Explainability.** Bấm "Vì sao gợi ý?" trên một thẻ để xem khía cạnh khớp, mức quan tâm w, điểm khen s, câu khen của người mua khác, câu người dùng từng viết và biểu đồ cảm xúc theo khía cạnh.

![Top-10, hạng 1–5](hinh_demo/demo_1_top10_1.png)

![Top-10, hạng 6–10](hinh_demo/demo_1_top10_2.png)

**Hình 6.1.** Bước 4 cho người dùng `AE327Q…4AQ` (trên: hạng 1–5, dưới: hạng 6–10): 6 sản phẩm thuộc nhóm thưa, gồm cả 4 hạng đầu. Nút xanh ở hạng 1 đánh dấu sản phẩm được giải thích ở Hình 6.3.

**Trang So sánh mô hình** đặt top-10 của E cạnh top-10 của một cấu hình khác (mặc định A, tức LightGCN); dòng thuộc nhóm thưa được tô nền.

![Trang So sánh mô hình](hinh_demo/demo_2_so_sanh.png)

**Hình 6.2.** So sánh A (LightGCN) và E cho cùng người dùng; hai danh sách trùng 6 sản phẩm. A có 8 sản phẩm thưa còn E có 6, nên E không phải lúc nào cũng thêm sản phẩm thưa; kết quả trên cả 300 người dùng ở mục 6.3.

![Trang Gợi ý, bước Explainability](hinh_demo/demo_3_giai_thich.png)

**Hình 6.3.** Bước 5 cho cùng người dùng, với sản phẩm hạng 1 (ốp lưng, nhóm thưa). Khía cạnh khớp là Tương thích / Vừa vặn (w = 20%, s = +0,50). Câu trích có nhắc "great price", nhưng Giá / Giá trị có s = 0 vì số review khen và chê giá bằng nhau, nên biểu đồ không có thanh ở khía cạnh này.

**Trang Opinion Mining.** Người xem dán một review tiếng Anh; demo chạy luật v3 ngay lúc đó, hiện khía cạnh, cảm xúc, điểm, câu bằng chứng và tô màu từ khía cạnh, cảm xúc, phủ định trong từng mệnh đề. Với review mẫu, mệnh đề "Fast shipping" bị bỏ qua vì nói về giao hàng, còn "doesn't … cheap" được đảo dấu thành khen.

**Trang Kết quả.** Bảng chỉ số trên test 1 của 8 cấu hình theo nhóm toàn bộ, thưa và dày.

## 6.3. Một vài con số trên dữ liệu demo

| Chỉ số (300 người dùng, top-10) | E | LightGCN (A) |
| --- | --- | --- |
| Tỷ lệ sản phẩm thưa trong top-10 | 4,1% | 3,2% |
| Số người dùng có ít nhất một sản phẩm thưa trong top-10 | 32 | 24 |
| Gợi ý có lời giải thích theo khía cạnh | 92,9% | 92,7% |
| Trong đó, riêng sản phẩm thưa | 48,4% | 48,4% |

284 trên 300 người dùng có hồ sơ khía cạnh; số còn lại vẫn nhận gợi ý, kèm dòng "Gợi ý dựa trên hành vi của người dùng tương tự".

## 6.4. Cách chạy

Chạy trên máy: `pip install -r requirements.txt` rồi `streamlit run demo/app.py`, hoặc dùng Docker (`docker build -t aspectrec . && docker run -p 8501:8501 aspectrec`). CD chỉ cập nhật bản công khai (nhánh `demo-live`) khi CI trên `main` xanh.

## 6.5. Giới hạn của demo

- **Demo vẫn hiển thị E của đợt 1**, tức có thành phần khía cạnh. Trên test 2, thêm khía cạnh vào điểm gộp làm giảm chất lượng xếp hạng (E-new kém B-new, mục 5.8.6), và B-new chưa có trong demo.
- Demo chỉ có 300 người dùng test 1, không gợi ý cho người dùng tùy ý.
- Ảnh sản phẩm tải trực tiếp từ máy chủ ảnh của Amazon, nên máy xem demo cần có mạng; nếu đường dẫn hỏng thì chỉ mất ảnh.
