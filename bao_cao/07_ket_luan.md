# Kết luận và hướng phát triển

## 1. Tóm tắt toàn bài

AspectRec giải quyết bài toán gợi ý sản phẩm thương mại điện tử trong điều kiện nhiều sản phẩm có ít tương tác. Hệ thống kết hợp lịch sử tương tác người dùng–sản phẩm, thông tin khía cạnh và cảm xúc khai thác từ review, cùng quan hệ trên đồ thị. Nhóm đã xây dựng và so sánh các baseline lọc cộng tác, triển khai Opinion Mining, thử nghiệm PPR và các cấu hình kết hợp, đồng thời tạo lời giải thích dựa trên khía cạnh và câu bằng chứng.

Kết quả chính: Thực nghiệm cho thấy PPR giúp cải thiện chất lượng xếp hạng chung trong các cấu hình đã thử nghiệm: B-new đạt NDCG@10 0,0077, cao hơn LightGCN (0,0063); LCCF-B đạt 0,0093, cao hơn LightCCF (0,0087). Tuy vậy, PPR chưa chứng minh được lợi ích ổn định trên nhóm sản phẩm thưa. Opinion Mining v3 đạt F1 phát hiện khía cạnh 0,65 và F1 bộ (khía cạnh, cảm xúc) 0,39. Trong 30 lời giải thích được chấm, tỷ lệ đúng trung bình ở cả hai tiêu chí đạt 71,7% (Kappa 0,75).

Ngược lại, chưa có bằng chứng đủ vững để kết luận PPR cải thiện ổn định khả năng gợi ý riêng cho nhóm sản phẩm thưa. Kết quả B* rất tích cực trên test 1 nhưng không lặp lại trên test 2. Tương tự, tín hiệu khía cạnh không chứng minh được đóng góp tích cực vào chất lượng xếp hạng: E-new kém B-new trên test 2, còn LCCF-E không tốt hơn LCCF-B. Do đó, kết luận phù hợp với kết quả hiện có là PPR có ích cho độ chính xác xếp hạng chung trong các cấu hình đã thử nghiệm, còn tín hiệu khía cạnh hiện có giá trị rõ hơn ở vai trò hỗ trợ lời giải thích thay vì cải thiện điểm xếp hạng.

## 2. Kết luận

### 2.1 Những việc đã làm được

- Xây dựng hệ thống gợi ý: triển khai và so sánh Popularity, BPR-MF, LightGCN; thử nghiệm thêm PPR và LightCCF.
- Kiểm chứng PPR: NDCG@10 tăng từ 0,0063 lên 0,0077 khi thêm PPR vào LightGCN trên test 2; với LightCCF, chỉ số tăng từ 0,0087 lên 0,0093.
- Xây dựng Opinion Mining: taxonomy 11 khía cạnh và luật v3; trên gold test đạt F1 khía cạnh 0,65, F1 bộ (khía cạnh, cảm xúc) 0,39.
- Đánh giá lời giải thích: 30 gợi ý được hai người chấm độc lập; tỷ lệ đúng trung bình ở cả hai tiêu chí là 71,7%, Kappa 0,75.

### 2.2 Những việc chưa làm được hoặc cần cải thiện

- PPR chưa cải thiện ổn định nhóm thưa: trên test 2, chênh lệch Recall@100 nhóm thưa của B* so với A là −0,0005, khoảng tin cậy 95% [−0,0032; 0,0022].
- Tín hiệu khía cạnh chưa giúp tăng chất lượng xếp hạng: E-new kém B-new; LCCF-E không vượt LCCF-B.
- Opinion Mining còn hạn chế: F1 khía cạnh 0,65 nhưng F1 khía cạnh–cảm xúc chỉ 0,39; còn lỗi từ đa nghĩa, khía cạnh ẩn và phủ định.
- Chất lượng giải thích chưa đồng đều: khía cạnh Tương thích / Vừa vặn đạt 44,4% đúng cả hai tiêu chí, so với 83,3% ở các khía cạnh còn lại. Trên 60 lời giải thích của test 2, tỷ lệ đúng cả hai tiêu chí chỉ còn 60,0%, dưới mục tiêu 70% (mục 5.8.7).
- Đánh giá mở rộng chưa hoàn tất: luật Opinion Mining v4, so sánh với mô hình học sâu/LLM, biến thể hồ sơ khía cạnh và bộ lọc lời giải thích đều dừng ngày 21/12/2026 vì thiếu thời gian. Một trong hai bản chấm lời giải thích trên test 2 do trợ lý AI thực hiện (mục 5.8.7).

## 3. Hướng phát triển

- Tối ưu và đánh giá PPR riêng theo từng backbone, chọn tham số trên validation và giữ test độc lập.
- Tạm giữ tín hiệu khía cạnh ở vai trò tạo lời giải thích; chỉ đưa vào điểm xếp hạng khi có bằng chứng cải thiện ổn định.
- Cải thiện Opinion Mining và lựa chọn câu bằng chứng, tập trung vào từ đa nghĩa, khía cạnh ẩn và phạm vi phủ định.
- Mở rộng tập gold và số lời giải thích được chấm; thử nghiệm trên danh mục sản phẩm và nhóm người dùng khác.
