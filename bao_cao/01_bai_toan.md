# 1. Bài toán

## 1.1. Phát biểu

Đề tài giải bài toán **gợi ý top-10 chia theo thời gian**.

- **Đầu vào:** mọi tương tác (người dùng, sản phẩm, số sao, review, thời điểm) xảy ra trước một mốc thời gian, và mã người dùng cần gợi ý.
- **Đầu ra:** 10 sản phẩm xếp đầu trong toàn bộ sản phẩm đã từng xuất hiện, trừ sản phẩm người dùng đã tương tác. Mỗi sản phẩm kèm điểm của từng thành phần và một lời giải thích trích từ review thật.
- **Đáp án đúng:** sản phẩm người dùng thực sự mua sau mốc. Chỉ người dùng có mua hàng sau mốc mới được chấm. Chỉ số chính là NDCG@10 và Recall@20; nhóm thưa báo thêm Recall@100 (mục 5.1).

Đề tài quan tâm riêng tới **sản phẩm thưa**, tức sản phẩm chỉ có 1–5 lượt tương tác trước mốc.

## 1.2. Câu hỏi nghiên cứu

- **RQ1.** Các baseline lọc cộng tác (Popularity, BPR-MF, LightGCN) gợi ý sản phẩm thưa kém tới mức nào so với sản phẩm dày?
- **RQ2.** Personalized PageRank (PPR) trên đồ thị Người dùng–Sản phẩm–Khía cạnh có cải thiện xếp hạng không, và ở nhóm sản phẩm nào?
- **RQ3.** Tín hiệu khía cạnh trích từ review có thêm thông tin ngoài lọc cộng tác và đồ thị không? Đó là thông tin cá nhân hóa, hay chỉ là chất lượng chung của sản phẩm?
- **RQ4.** Khai phá ý kiến dựa trên từ điển trích khía cạnh và cảm xúc chính xác tới đâu, và hay sai ở đâu?
- **RQ5** (thêm ở thí nghiệm 2). PPR và khía cạnh có còn giúp khi gộp với một mô hình nền mạnh hơn LightGCN (LightCCF, 2025) không?

RQ1–RQ4 được trả lời ở mục 5.3, RQ5 ở mục 5.8.6.

## 1.3. Dữ liệu

Đề tài dùng bộ Amazon Reviews 2023 (Hou và cộng sự, 2024), danh mục Cell Phones & Accessories, và Opinion Lexicon của Hu & Liu (2004). Tiền xử lý gồm: giữ lần tương tác đầu tiên của mỗi cặp (người dùng, `parent_asin`); cắt cửa sổ 1/10/2021–31/3/2023, vì sau tháng 3/2023 dữ liệu bị thu thập thiếu; giữ người dùng có ít nhất 5 tương tác. Đề tài **không lọc phía sản phẩm** và **không lấy mẫu người dùng**, vì cả hai đều làm mất hoặc xếp nhầm nhóm sản phẩm thưa. Kết quả còn 42.939 người dùng, 87.521 sản phẩm và 327.916 tương tác (mật độ 8,7 × 10⁻⁵).

Dữ liệu được chia theo thời gian, tỷ lệ 80 / 10 / 10. Thí nghiệm 2 thêm tập test 2 là tháng 4/2023, nằm ngoài cửa sổ trên:

| Tập | Khoảng thời gian | Tương tác | Người dùng được chấm | Dùng để |
| --- | --- | --- | --- | --- |
| Train | trước 21/1/2023 | 262.332 | | Huấn luyện, dựng hồ sơ khía cạnh và đồ thị |
| Validation | 21/1 – 27/2/2023 | 32.792 | 12.036 | Chọn mọi tham số |
| Test 1 | 27/2 – 31/3/2023 | 32.792 | 11.650 | Đợt 1, chạy một lần |
| Test 2 | 1/4 – 30/4/2023 | 7.420 | 3.206 | Thí nghiệm 2, chạy một lần sau khi đóng băng giao thức |

Khi chấm một tập, mọi mô hình, hồ sơ và đồ thị được dựng lại trên toàn bộ dữ liệu trước tập đó, và chỉ người dùng đã có lịch sử mới được chấm. Tháng 4/2023 thuộc phần dữ liệu bị thu thập thiếu, nên test 2 nhỏ hơn nhiều so với test 1 (3.206 so với 11.650 người dùng được chấm). Test 2 chỉ dùng để xác nhận hoặc bác bỏ kết luận, không để so con số tuyệt đối.

Nhóm độ thưa được đếm **chỉ trên dữ liệu học** của tập đang chấm:

| Nhóm | Định nghĩa | Test 1: lượt mua / người dùng | Test 2: lượt mua / người dùng |
| --- | --- | --- | --- |
| Thưa | 1–5 tương tác | 6.590 (22,6%) / 4.718 | 1.695 (22,8%) / 1.231 |
| Dày | > 5 tương tác | 13.003 (44,5%) / 7.388 | 3.578 (48,2%) / 1.998 |
| Chưa xuất hiện | 0 tương tác | 9.619 (32,9%) / 5.544 | 2.147 (28,9%) / 1.319 |

Khoảng một phần ba lượt mua ở test 1 và gần 30% ở test 2 là sản phẩm chưa từng xuất hiện trong dữ liệu học. Không thành phần nào gợi ý được chúng, nên Recall toàn bộ không thể đạt 1. Đây là giới hạn của phạm vi đề tài.

## 1.4. Chống rò rỉ dữ liệu

- Hồ sơ khía cạnh, đồ thị, độ phổ biến và nhóm độ thưa chỉ dùng dữ liệu trước mốc chia. Review của các lượt mua trong validation và test không được dùng, vì riêng việc có review đã cho biết người dùng mua sản phẩm đó.
- Code tự dừng khi dữ liệu học có tương tác không sớm hơn mốc chia (`aspectrec/cfdata.py`); dữ liệu demo được kiểm tra lại theo cùng quy tắc, kể cả việc danh sách gợi ý không chứa sản phẩm người dùng đã tương tác (`aspectrec/schema.py`).
- Mọi tham số được chọn trên validation. Tuy vậy, test 1 đã được dùng thêm một lần cho phân tích bổ sung ở mục 5.5, nên không còn độc lập với các lựa chọn làm sau đó. Vì thế thí nghiệm 2 ghi mọi lựa chọn vào `results/thi_nghiem_2/giao_thuc.md`, đóng băng ở commit `ae152fe`, rồi mới chạy test 2 một lần. Phân tích làm sau khi đã xem test được ghi là phân tích bổ sung.
