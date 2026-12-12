# 1. Bài toán

> Bản nháp, viết ngày 12/12/2026 từ đề xuất bản 3.3. Số liệu dữ liệu lấy từ `data/w18_all_end0331/stats.json` và báo cáo khả thi dữ liệu.

## 1.1. Phát biểu

Đề tài giải bài toán **gợi ý top-K chia theo thời gian**. Hệ thống nhận mọi tương tác (người dùng, sản phẩm, số sao, review, thời điểm) xảy ra trước một mốc thời gian. Với mỗi người dùng có mua hàng sau mốc đó, hệ thống xếp hạng toàn bộ sản phẩm đã từng xuất hiện và trả về 10 sản phẩm đứng đầu. Sản phẩm người dùng thực sự mua sau mốc là đáp án đúng.

Đề tài quan tâm riêng tới **sản phẩm thưa**, tức sản phẩm chỉ có 1–5 lượt tương tác trước mốc. Câu hỏi trung tâm là: ý kiến trong review và cấu trúc đồ thị có giúp gợi ý những sản phẩm này tốt hơn so với chỉ dùng lịch sử mua không, và nếu có thì phần giúp được đến từ việc khớp đúng điều người dùng quan tâm, hay chỉ từ việc biết sản phẩm nào được khen nhiều.

| | Đầu vào | Đầu ra |
| --- | --- | --- |
| Hệ thống | Mã người dùng | Top-10 sản phẩm; mỗi sản phẩm kèm điểm của từng thành phần và một lời giải thích trích từ review thật |
| Thực nghiệm | Dữ liệu đã chia train / validation / test | Chỉ số xếp hạng theo mô hình và theo nhóm độ thưa, bảng ablation, chất lượng Opinion Mining |

## 1.2. Câu hỏi nghiên cứu

- **RQ1.** Các baseline lọc cộng tác (Popularity, BPR-MF, LightGCN) gợi ý sản phẩm thưa kém tới mức nào so với sản phẩm dày?
- **RQ2.** Thêm Personalized PageRank trên đồ thị Người dùng–Sản phẩm–Khía cạnh có cải thiện xếp hạng không, và cải thiện ở nhóm sản phẩm nào?
- **RQ3.** Tín hiệu khía cạnh trích từ review có thêm thông tin ngoài lọc cộng tác và đồ thị không? Thông tin đó là cá nhân hóa, hay chỉ là chất lượng chung của sản phẩm?
- **RQ4.** Phương pháp khai phá ý kiến dựa trên từ điển trích khía cạnh và cảm xúc chính xác tới đâu, và hay sai ở đâu?

## 1.3. Dữ liệu

**Nguồn.** Bộ Amazon Reviews 2023 (Hou và cộng sự, 2024), danh mục Cell Phones & Accessories, gồm 20,8 triệu review. Mỗi review có mã người dùng, mã sản phẩm (`parent_asin`), số sao, tiêu đề, nội dung và thời điểm. Ngoài ra đề tài dùng Opinion Lexicon của Hu & Liu (6.789 từ cảm xúc) và bộ review điện thoại có gán nhãn của Hu & Liu (Nokia 6610) để đối chiếu.

**Tiền xử lý.** Có bốn bước:
1. Mỗi cặp (người dùng, sản phẩm) chỉ giữ lần tương tác đầu tiên. Dùng `parent_asin` để gộp các biến thể màu và dung lượng của cùng một sản phẩm.
2. Cắt cửa sổ thời gian từ 1/10/2021 đến 31/3/2023. Sau tháng 3/2023, số review mỗi tháng tụt từ khoảng 200 nghìn xuống còn vài chục nghìn, tức dữ liệu bị thu thập thiếu. Giữ phần đuôi này thì tập test sẽ có phân bố khác hẳn tập validation.
3. Giữ người dùng có ít nhất 5 tương tác trong cửa sổ. **Không lọc phía sản phẩm**, vì lọc 5-core cả hai phía sẽ xóa đúng nhóm sản phẩm thưa cần nghiên cứu.
4. Không lấy mẫu người dùng. Lấy mẫu làm nhóm độ thưa bị sai: khi lấy 15.000 người, 14,8% sản phẩm bị xếp vào nhóm thưa thực ra có hơn 50 tương tác trên toàn bộ dữ liệu.

| Chỉ số sau tiền xử lý | Giá trị |
| --- | --- |
| Người dùng / sản phẩm / tương tác | 42.939 / 87.521 / 327.916 |
| Mật độ ma trận tương tác | 8,7 × 10⁻⁵ |
| Tương tác mỗi người dùng | trung vị 6, p90 = 12 |
| Sản phẩm chỉ có 1 tương tác | 57,8% |
| Số từ mỗi review | trung vị 30; 14% review có ≤ 5 từ |
| Số sao | 66,9% là 5 sao, 6,9% là 1 sao |

**Chia theo thời gian.** Sắp xếp mọi tương tác theo thời điểm rồi cắt theo tỷ lệ 80 / 10 / 10:

| Tập | Khoảng thời gian | Số tương tác | Dùng để |
| --- | --- | --- | --- |
| Train | trước 21/1/2023 | 262.332 | Huấn luyện, dựng hồ sơ khía cạnh và đồ thị |
| Validation | 21/1 → 27/2/2023 | 32.792 | Chọn siêu tham số và trọng số gộp |
| Test | 27/2 → 31/3/2023 | 32.792 | Chạy một lần sau khi đã chốt cấu hình |

Khi chấm test, mọi mô hình, hồ sơ và đồ thị được dựng lại trên train + validation. Chỉ người dùng đã có tương tác trước mốc chia mới được chấm: 12.036 người ở validation và 11.650 người ở test.

**Nhóm độ thưa.** Số tương tác của mỗi sản phẩm được đếm **chỉ trong dữ liệu học** (train khi chấm validation, train + validation khi chấm test):

| Nhóm | Định nghĩa | Lượt mua trong test | Người dùng có lượt mua thuộc nhóm |
| --- | --- | --- | --- |
| Thưa | 1–5 tương tác | 6.590 (22,6%) | 4.718 |
| Dày | > 5 tương tác | 13.003 (44,5%) | 7.388 |
| Chưa xuất hiện | 0 tương tác | 9.619 (32,9%) | 5.544 |

Khoảng một phần ba lượt mua trong test là sản phẩm chưa từng xuất hiện trong dữ liệu học. Không thành phần nào của đề tài gợi ý được những sản phẩm này, nên Recall trên toàn bộ bị chặn trên ở khoảng 0,67. Đây là giới hạn của phạm vi đề tài.

## 1.4. Chống rò rỉ dữ liệu

- Hồ sơ khía cạnh, đồ thị, độ phổ biến và nhóm độ thưa chỉ dùng dữ liệu trước mốc chia.
- Review của các lượt mua trong validation và test không được dùng ở đâu cả, vì riêng việc có review đã cho biết người dùng mua sản phẩm đó.
- Trọng số gộp được chọn trên validation, không chọn trên test.
- Có test tự động kiểm tra mọi dữ liệu dùng để dựng đặc trưng đều có thời điểm trước mốc chia. Dữ liệu xuất cho demo cũng được kiểm tra lại theo cùng quy tắc.
