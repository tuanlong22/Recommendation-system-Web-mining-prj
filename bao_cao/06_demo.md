# 6. Demo

> Ảnh chụp ngày 12/12/2026 trên dữ liệu demo thật, lưu ở `bao_cao/hinh_demo/`. Số liệu mục 6.3 tính từ `artifacts/demo/` (`recs.csv`, `items.csv`, `user_profile.csv`).

## 6.1. Mục đích và dữ liệu

Demo là một ứng dụng Streamlit (`demo/app.py`), chạy công khai tại **https://nhom7-web-mining.streamlit.app/**. Người xem chọn một người dùng và thấy toàn bộ quá trình: người đó quan tâm khía cạnh nào, hệ thống gợi ý gì, vì sao gợi ý, và gợi ý khác LightGCN ở đâu.

Demo **chỉ đọc kết quả đã tính sẵn**, không chạy mô hình. Dữ liệu trong `artifacts/demo/` được xuất từ lần chạy test 1 trên Kaggle ở đợt 1:
- 300 người dùng test 1, một nửa chọn trong số người có mua sản phẩm thưa;
- top-10 của 8 cấu hình (Popularity, BPR-MF, A–E và D′), kèm phần đóng góp của từng thành phần vào điểm;
- hồ sơ khía cạnh, lịch sử mua và câu bằng chứng từ review của dữ liệu học;
- chỉ số trên test 1 theo từng nhóm sản phẩm.

Khi mở, demo kiểm tra dữ liệu theo schema chung (`aspectrec/schema.py`), gồm cả hai lỗi rò rỉ: review có thời điểm sau mốc chia, và gợi ý lại sản phẩm người dùng đã mua.

## 6.2. Các màn hình

**Tab Gợi ý.** Bên trái là mức quan tâm w_u(a) của người dùng theo 11 khía cạnh và lịch sử mua. Bên phải là top-10 của hệ thống E, mỗi sản phẩm có một thanh cho biết LightGCN, PPR và khớp khía cạnh đóng góp bao nhiêu vào điểm, kèm thẻ giải thích: câu khen trích từ review của người mua khác và câu người dùng từng viết về khía cạnh đó.

![Tab Gợi ý](hinh_demo/demo_1_goi_y.png)

**Hình 6.1.** Tab Gợi ý cho một người dùng có sản phẩm thưa trong top-10.

**Tab So sánh mô hình.** Đặt top-10 của E cạnh top-10 của một cấu hình khác (mặc định LightGCN); sản phẩm thưa được tô nền để thấy ngay cấu hình nào chạm được tới chúng.

![Tab So sánh mô hình](hinh_demo/demo_2_so_sanh.png)

**Hình 6.2.** So sánh top-10 của LightGCN và E cho cùng người dùng ở Hình 6.1; dòng tô nền là sản phẩm thưa. Với người dùng này, LightGCN có 8 sản phẩm thưa còn E có 6, nên E không phải lúc nào cũng thêm sản phẩm thưa; tính trên cả 300 người dùng thì E vẫn có nhiều hơn (mục 6.3).

**Tab Opinion Mining.** Người xem dán một review tiếng Anh bất kỳ; demo chạy luật v3 ngay lúc đó và hiện khía cạnh, chiều cảm xúc, điểm và câu bằng chứng. Từ khía cạnh được gạch chân, từ khen tô xanh, từ chê tô đỏ, nên thấy được vì sao phương pháp ra kết quả như vậy.

![Tab Opinion Mining](hinh_demo/demo_3_opinion_mining.png)

**Hình 6.3.** Tab Opinion Mining với review mẫu. Mệnh đề "Fast shipping" bị bỏ qua vì nói về giao hàng; "doesn't … cheap" được đảo dấu thành khen.

**Tab Kết quả.** Bảng chỉ số trên test 1 của 8 cấu hình theo nhóm toàn bộ, thưa và dày; người xem chọn chỉ số cần hiện.

## 6.3. Một vài con số trên dữ liệu demo

| Chỉ số (300 người dùng, top-10) | E | LightGCN (A) |
| --- | --- | --- |
| Tỷ lệ sản phẩm thưa trong top-10 | 4,1% | 3,2% |
| Số người dùng có ít nhất một sản phẩm thưa trong top-10 | 32 | 24 |
| Gợi ý có lời giải thích theo khía cạnh | 92,9% | 92,7% |
| Trong đó, riêng sản phẩm thưa | 48,4% | 48,4% |

284 trên 300 người dùng có hồ sơ khía cạnh. Những người còn lại vẫn nhận được gợi ý, kèm dòng "Gợi ý dựa trên hành vi của người dùng tương tự".

## 6.4. Cách chạy

Chạy trên máy: `pip install -r requirements.txt` rồi `streamlit run demo/app.py`, hoặc dùng Docker (`docker build -t aspectrec . && docker run -p 8501:8501 aspectrec`). Mỗi lần push, CI chạy lint, test và build thử ảnh Docker; khi CI trên `main` xanh, CD cập nhật nhánh `demo-live` mà Streamlit Community Cloud theo dõi, nên bản công khai chỉ cập nhật khi code đã qua kiểm tra.

## 6.5. Giới hạn của demo

- **Demo vẫn hiển thị kết quả của đợt 1.** Hệ thống chính trong demo là E, có thành phần khía cạnh. Trên test 2, thêm khía cạnh vào điểm gộp làm giảm chất lượng xếp hạng (E-new kém B-new, mục 5.8.6), và cấu hình B-new chưa được đưa vào demo.
- Bộ dữ liệu đã chia không kèm metadata, nên sản phẩm hiển thị bằng mã ASIN thay vì tên và ảnh.
- Demo chỉ có 300 người dùng test 1, không gợi ý cho người dùng tùy ý.
- Thanh bên in thời điểm chia dữ liệu ở dạng thô (`2023-02-27 05:12:09.229000`).
