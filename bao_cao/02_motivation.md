# 2. Motivation

> Bản nháp, viết ngày 12/12/2026. Các con số về baseline lấy từ lần chạy Kaggle ngày 12/12/2026 (`results/kaggle_2026-12-12/`).

## 2.1. Sản phẩm thưa là phần lớn của danh mục

Trong dữ liệu học của tập test có 83.021 sản phẩm, và 85,9% trong số đó chỉ có 1–5 lượt tương tác. Riêng sản phẩm có đúng một lượt tương tác đã chiếm 57,8% danh mục. Những sản phẩm này cũng không phải chuyện hiếm ở phía người dùng: 22,6% lượt mua trong tập test là sản phẩm thưa, đến từ 4.718 người, tức khoảng 40% số người dùng được chấm.

Một hệ gợi ý không gợi ý được sản phẩm thưa sẽ chỉ xoay quanh một nhóm nhỏ sản phẩm quen thuộc. Người mua ít thấy lựa chọn mới, còn sản phẩm mới hoặc ít người biết khó có cơ hội được mua lần đầu.

## 2.2. Lọc cộng tác gần như bỏ qua sản phẩm thưa

Lọc cộng tác học sở thích từ việc ai mua gì. Sản phẩm chỉ có một hai lượt mua thì có rất ít tín hiệu để học. Trên tập test, cả ba baseline đều xác nhận điều này:

| Baseline | NDCG@10, sản phẩm dày | NDCG@10, sản phẩm thưa | Trúng top-10, thưa (trên 6.590 lượt) |
| --- | --- | --- | --- |
| Popularity | 0,0063 | 0,0000 | 0 |
| BPR-MF | 0,0034 | 0,0000 | 0 |
| LightGCN | 0,0170 | 0,0001 | 1 |

LightGCN là baseline mạnh nhất, nhưng cũng chỉ trúng 1 lượt mua sản phẩm thưa trong top-10. Thứ hạng trung vị của sản phẩm thưa đúng là 9.752 trên 83.021, tức mô hình có đẩy chúng lên so với Popularity (22.594), nhưng còn rất xa top-10.

## 2.3. Review chứa thông tin mà lượt mua không có

Một lượt mua chỉ cho biết người dùng chọn sản phẩm nào. Review cho biết thêm hai điều: người dùng quan tâm tới điều gì (pin, độ bền, vừa vặn…), và sản phẩm được khen hay chê ở điểm nào. Thông tin này có cả ở sản phẩm thưa: khoảng ba phần tư review trong train nhắc ít nhất một khía cạnh, và 79% sản phẩm thưa có hồ sơ khía cạnh dựng từ review.

Trước khi xây hệ thống, nhóm đã thử xem tín hiệu này có phân biệt được sản phẩm người dùng sẽ mua không. Trên validation, mỗi cặp (người dùng, sản phẩm đúng) được ghép với một sản phẩm ngẫu nhiên cùng nhóm, rồi đo AUC của điểm khớp khía cạnh. Kết quả là 0,63 ở nhóm thưa, cao hơn mức ngẫu nhiên 0,5. Tuy vậy, điểm chất lượng chung không cá nhân hóa Q(i) đạt 0,66, còn cao hơn. Vì vậy đề tài phải tách được hai phần: khớp sở thích cá nhân và chất lượng chung (cấu hình đối chứng D′, mục 4.5).

## 2.4. Đồ thị nối được những sản phẩm ít tương tác

Personalized PageRank lan truyền mức liên quan từ người dùng qua nhiều bước trên đồ thị. Một sản phẩm thưa chỉ cần nối với một người dùng "gần" người được gợi ý là đã nhận được điểm. Khi thêm nút khía cạnh, sản phẩm thưa còn được nối gián tiếp qua những khía cạnh mà người dùng quan tâm. Đây là giả thuyết đề tài muốn kiểm tra: liệu đường đi qua khía cạnh có giúp chạm tới sản phẩm thưa không.

## 2.5. Gợi ý cần giải thích được

Ngoài độ chính xác, người dùng tin gợi ý hơn khi biết vì sao sản phẩm được gợi ý. Opinion Mining cho sẵn câu bằng chứng từ review thật, nên hệ thống có thể giải thích kiểu "Gợi ý vì bạn hay nhắc tới **độ bền**; người mua sản phẩm này nói: 'Very sturdy'". Lời giải thích không do mô hình sinh ra, nên không bịa.

## 2.6. Gắn với nội dung môn học

Đề tài ghép ba chủ đề của môn Khai phá web vào một hệ thống:

| Chủ đề | Thành phần | Vai trò |
| --- | --- | --- |
| Recommendation Systems | LightGCN (và hai baseline) | Học sở thích từ lịch sử tương tác |
| Opinion Mining | Khai phá ý kiến theo khía cạnh dựa trên từ điển (Hu & Liu, 2004) | Trích (khía cạnh, cảm xúc, câu bằng chứng), dựng hồ sơ người dùng và sản phẩm |
| Link Analysis | Personalized PageRank trên đồ thị Người dùng–Sản phẩm–Khía cạnh | Lan truyền mức liên quan, nối tới sản phẩm ít tương tác |

## 2.7. Giả thuyết

Trước khi chạy thực nghiệm, nhóm đặt sáu giả thuyết. Kết quả kiểm tra nằm ở mục 5.3.

| ID | Giả thuyết |
| --- | --- |
| H1 | Mọi baseline lọc cộng tác đều kém hẳn ở nhóm thưa so với nhóm dày |
| H2 | PPR thuần chỉ cải thiện ít so với LightGCN, vì cả hai cùng lan truyền trên đồ thị người dùng–sản phẩm |
| H3 | Nút khía cạnh và điểm khớp khía cạnh giúp nhóm thưa nhiều hơn nhóm dày |
| H4 | Hệ thống đề xuất tốt nhất ở nhóm thưa và ngang LightGCN ở nhóm dày |
| H5 | Phương pháp từ điển có precision phát hiện khía cạnh cao hơn recall |
| H6 | Khớp sở thích cá nhân mang thêm thông tin ngoài chất lượng chung |
