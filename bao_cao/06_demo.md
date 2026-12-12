# 6. Demo

> Bản nháp, viết ngày 12/12/2026. Ảnh chụp ngày 12/12/2026 trên dữ liệu demo thật, lưu ở `bao_cao/hinh_demo/`.

## 6.1. Mục đích và dữ liệu

Demo là một ứng dụng Streamlit (`demo/app.py`) cho người xem chọn một người dùng và thấy toàn bộ quá trình: người đó quan tâm khía cạnh nào, hệ thống gợi ý gì, vì sao gợi ý, và gợi ý khác LightGCN ở đâu.

Demo **chỉ đọc kết quả đã tính sẵn**, không chạy mô hình bên trong. Dữ liệu nằm trong `artifacts/demo/`, được xuất từ lần chạy test trên Kaggle:
- 300 người dùng test, một nửa được chọn trong số người có mua sản phẩm thưa trong test;
- top-10 của 8 mô hình (Popularity, BPR-MF, A–E và D′), kèm phần đóng góp của từng thành phần vào điểm;
- hồ sơ khía cạnh, lịch sử mua và câu bằng chứng từ review train;
- các chỉ số trên test theo từng nhóm sản phẩm.

Khi mở, demo kiểm tra dữ liệu theo schema chung (`aspectrec/schema.py`). Phần kiểm tra này gồm cả hai lỗi rò rỉ: review có thời điểm sau mốc chia, và gợi ý lại sản phẩm người dùng đã mua. Nếu chưa có dữ liệu thật, demo chạy bằng dữ liệu giả và hiện cảnh báo rõ ràng.

## 6.2. Các màn hình

**Tab Gợi ý.**
- Bên trái là biểu đồ mức quan tâm w_u(a) của người dùng theo 11 khía cạnh, và lịch sử mua trong train (có ghi sản phẩm thuộc nhóm thưa hay dày).
- Bên phải là top-10 của hệ thống E. Mỗi sản phẩm có một thanh cho biết LightGCN, PPR và S_Aspect mỗi thành phần đóng góp bao nhiêu vào điểm.
- Bên dưới là thẻ giải thích cho từng sản phẩm: câu khen trích từ review của người mua khác, câu người dùng từng viết về khía cạnh đó, và điểm cảm xúc theo khía cạnh của sản phẩm.

![Tab Gợi ý](hinh_demo/demo_1_goi_y.png)

**Hình 6.1.** Tab Gợi ý cho một người dùng có sản phẩm thưa trong top-10. Ảnh chụp đầy đủ cả 10 thẻ giải thích: `hinh_demo/demo_1_goi_y_day_du.png`.

**Tab So sánh mô hình.** Đặt top-10 của E cạnh top-10 của một mô hình khác (mặc định là LightGCN). Sản phẩm thuộc nhóm thưa được tô nền để thấy ngay mô hình nào chạm được tới chúng. Ở thanh bên có tùy chọn chỉ hiện những người dùng có sản phẩm thưa trong top-10 của E.

![Tab So sánh mô hình](hinh_demo/demo_2_so_sanh.png)

**Hình 6.2.** So sánh top-10 của LightGCN và E cho cùng người dùng ở Hình 6.1; dòng tô nền là sản phẩm thưa. Với người dùng này, LightGCN có 8 sản phẩm thưa, còn E có 6. Ví dụ này cho thấy E không phải lúc nào cũng thêm sản phẩm thưa; tính trên 300 người dùng thì E vẫn nhiều hơn (mục 6.3).

**Tab Opinion Mining.** Người xem dán một review tiếng Anh bất kỳ. Demo chạy luật v3 ngay lúc đó và hiện ra khía cạnh, chiều cảm xúc, điểm và câu bằng chứng. Trong văn bản, từ khía cạnh được gạch chân, từ khen tô xanh và từ chê tô đỏ, nên thấy được vì sao phương pháp ra kết quả như vậy. Tab này chạy trực tiếp vì phương pháp từ điển rất nhẹ.

![Tab Opinion Mining](hinh_demo/demo_3_opinion_mining.png)

**Hình 6.3.** Tab Opinion Mining với review mẫu. Mệnh đề "Fast shipping" bị bỏ qua vì nói về giao hàng; "doesn't … cheap" được đảo dấu thành khen.

**Tab Kết quả.** Bảng chỉ số của 8 mô hình theo nhóm toàn bộ, thưa, dày và chưa thấy; người xem chọn chỉ số cần hiện.

![Tab Kết quả](hinh_demo/demo_4_ket_qua.png)

**Hình 6.4.** Tab Kết quả, chỉ số trên tập test.

## 6.3. Một vài con số trên dữ liệu demo

| Chỉ số | E | LightGCN (A) |
| --- | --- | --- |
| Tỷ lệ sản phẩm thưa trong top-10 | 4,1% | 3,2% |
| Số người dùng (trên 300) có ít nhất một sản phẩm thưa trong top-10 | 32 | 24 |
| Gợi ý có lời giải thích theo khía cạnh | 92,9% | 92,7% |
| Trong đó, riêng sản phẩm thưa | 48,4% | 48,4% |

284 trên 300 người dùng có hồ sơ khía cạnh. Những người còn lại vẫn nhận được gợi ý, kèm dòng "Gợi ý dựa trên hành vi của người dùng tương tự".

**Tốc độ.** Mình đo phía máy chủ bằng công cụ kiểm thử của Streamlit, trên dữ liệu 300 người dùng:
- Lần mở đầu tiên (nạp dữ liệu và kiểm tra schema): khoảng 4 giây.
- Đổi người dùng: trung vị 0,83 giây, chậm nhất 1,25 giây.
- Chạy Opinion Mining cho một review: dưới 1 giây.

Số đo này chưa tính thời gian trình duyệt vẽ giao diện. Ban đầu mỗi thao tác mất khoảng 2 giây, vì hồ sơ khía cạnh bị dựng lại sau mỗi lần bấm. Sau khi đưa phần này vào bộ nhớ đệm, thao tác đã nhanh như trên. Mục tiêu dưới 1 giây gần như đạt, trừ vài người dùng có nhiều dữ liệu nhất.

## 6.4. Cách chạy

```bash
pip install -r requirements.txt
streamlit run demo/app.py
```

Hoặc chạy bằng Docker: `docker build -t aspectrec . && docker run -p 8501:8501 aspectrec`. CI build và chạy thử ảnh Docker ở mỗi lần push. Sau khi CI trên `main` xanh, CD đẩy ảnh lên GHCR và cập nhật nhánh `demo-live` cho Streamlit Community Cloud.

## 6.5. Giới hạn của demo

- Bộ dữ liệu đã chia không kèm metadata, nên sản phẩm hiển thị bằng mã ASIN thay vì tên và ảnh. Có thể nối thêm file meta của Amazon Reviews 2023 nếu còn thời gian.
- Demo chỉ có 300 người dùng test, không gợi ý cho người dùng tùy ý.
- Dòng tham số ở thanh bên in thời điểm chia dữ liệu ở dạng thô (`2023-02-27 05:12:09.229000`), nên rút gọn còn ngày.
