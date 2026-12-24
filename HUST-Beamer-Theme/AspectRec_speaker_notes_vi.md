# AspectRec: kịch bản thuyết trình (tiếng Việt)

Dùng cùng `AspectRec_final_presentation.pdf`, số thứ tự trùng với số slide. Nội dung giống phần `\speakernote` trong file `.tex`; sửa một bên thì sửa cả bên kia.

Thời lượng gợi ý: khoảng 15 phút cho 16 slide, tính cả lúc dừng, chỉ vào hình và chuyển slide. Thời gian ghi ở từng slide là ước lượng, nên đọc thử và bấm giờ trước buổi thuyết trình.

## Slide 1. Title

*Khoảng 35 giây*

Kính chào thầy cô và các bạn. Nhóm 7 xin trình bày đề tài môn Web Mining: AspectRec, hệ thống gợi ý hướng tới những sản phẩm có rất ít lượt mua. Ý tưởng của nhóm là ghép ba nguồn thông tin: lịch sử mua hàng, cấu trúc đồ thị và nội dung review. Câu hỏi quan trọng là từng nguồn đóng góp được bao nhiêu, và nhóm sẽ trả lời bằng thực nghiệm, kể cả khi kết quả không như mong đợi. Trước hết, mời thầy cô và các bạn xem qua lộ trình của bài nói.

## Slide 2. Presentation roadmap

*Khoảng 40 giây*

Bài nói có năm phần. Nhóm bắt đầu từ bài toán và dữ liệu, sau đó giới thiệu năm baseline và chỉ ra chỗ chúng còn yếu. Phần thứ ba là phương pháp, gồm ba tín hiệu được gộp thành một điểm xếp hạng. Phần thứ tư là cách đánh giá, với hai tập test tách biệt. Cuối cùng là kết quả. Xuyên suốt bài, xin hãy nhớ một câu hỏi: tín hiệu nào thật sự cải thiện thứ hạng, và cải thiện cho nhóm sản phẩm nào? Bây giờ chúng ta vào bài toán.

## Slide 3. Problem: rank ten products for each user

*Khoảng 55 giây*

Bài toán được đặt như sau. Tại một mốc thời gian, hệ thống biết mọi lượt mua và review trước đó, rồi xếp hạng toàn bộ danh mục cho từng người dùng và đưa ra mười sản phẩm. Gợi ý được tính là đúng nếu người đó thật sự mua sản phẩm sau mốc. Nhóm chia sản phẩm theo số tương tác trong dữ liệu học: sản phẩm thưa có từ một đến năm, sản phẩm dày có trên năm. Sản phẩm chưa từng xuất hiện thì không gợi ý được. Tiếp theo, mời mọi người xem dữ liệu.

## Slide 4. Data are split by time to prevent leakage

*Khoảng 60 giây*

Nhóm dùng Amazon Reviews 2023, danh mục điện thoại và phụ kiện. Dữ liệu được chia theo thời gian: train, validation để chọn tham số, rồi test 1. Test 2 là tháng tư năm 2023, chỉ chấm một lần để kiểm chứng, và nhỏ hơn vì tháng đó dữ liệu thu thập thiếu. Nguyên tắc chống rò rỉ là mọi thứ, từ mô hình tới việc xếp nhóm thưa hay dày, chỉ dùng dữ liệu trước mốc. Nhóm không lọc bớt sản phẩm, vì làm vậy sẽ xóa đúng phần cần nghiên cứu. Vậy nhóm thưa quan trọng tới đâu?

## Slide 5. Sparse products fill the catalogue but offer little signal

*Khoảng 45 giây*

Hình trên đếm sản phẩm: ở cả ba tập, sản phẩm thưa chiếm khoảng tám mươi lăm đến tám mươi bảy phần trăm danh mục. Hình dưới đếm lượt mua, nên màu đỏ ngắn lại: từng sản phẩm thưa bán rất ít, nhưng cộng lại vẫn hơn một phần năm nhu cầu. Lọc cộng tác chỉ học từ việc ai mua gì, nên vài lượt mua là không đủ. Nhưng ta còn hai nguồn khác: review cho biết người dùng quan tâm gì, và đồ thị có thể nối tới sản phẩm chỉ qua một lượt mua. Trước hết, hãy xem các mô hình hiện có làm được tới đâu.

## Slide 6. Five baselines almost never reach sparse products

*Khoảng 65 giây*

Nhóm so với năm baseline. Popularity gợi ý hàng bán chạy cho mọi người. BPR-MF học một vector cho mỗi người dùng và sản phẩm. LightGCN lan truyền các vector đó trên đồ thị mua hàng. Hai mô hình năm 2025 đều dựa trên LightGCN: CAGED chỉnh trọng số cạnh để giảm thiên lệch phổ biến, LightCCF thêm học tương phản. Trên test 1, LightCCF mạnh nhất, CAGED gần trùng LightGCN. Nhưng ở sản phẩm thưa, tất cả gần như bằng không: trong 6.590 lượt mua, LightGCN trúng một, LightCCF trúng bốn. Từ đó nhóm đặt ra năm câu hỏi.

## Slide 7. Five research questions

*Khoảng 50 giây*

Câu hỏi thứ nhất đo xem lọc cộng tác kém tới đâu ở sản phẩm thưa. Câu thứ hai hỏi Personalized PageRank, gọi tắt là PPR, có giúp xếp hạng không và giúp nhóm nào. Câu thứ ba tinh tế hơn: nếu khía cạnh có ích, đó là vì hiểu người dùng, hay chỉ vì sản phẩm vốn được khen nhiều? Câu thứ tư kiểm tra chất lượng Opinion Mining. Câu thứ năm được thêm ở đợt hai: với mô hình nền mạnh hơn LightGCN, các thành phần này còn tác dụng không? Để trả lời, ta đi vào phương pháp.

## Slide 8. AspectRec at a glance: three signals, one ranking

*Khoảng 55 giây*

Đây là toàn cảnh hệ thống. Từ lịch sử mua hàng, LightGCN học ra điểm thứ nhất. Từ review, Opinion Mining tạo hồ sơ khía cạnh cho người dùng và sản phẩm. Hồ sơ này đi theo hai đường: thêm nút khía cạnh vào đồ thị để chạy PPR, và tính điểm khớp trực tiếp. Ba điểm được chuẩn hóa rồi cộng có trọng số để ra top 10. Đường nét đứt là câu bằng chứng, chỉ dùng để giải thích. Nhờ gộp sau huấn luyện, nhóm bật tắt được từng phần để đo đóng góp. Ta bắt đầu với Opinion Mining.

## Slide 9. Opinion Mining turns a review into aspect–sentiment pairs

*Khoảng 60 giây*

Ví dụ: pin dùng được hai ngày, nhưng camera chụp thiếu sáng không tốt. Hệ thống tách câu tại chữ “but”, nhờ vậy lời khen pin không lẫn với lời chê camera. Mỗi mệnh đề cho ra một khía cạnh, một chiều cảm xúc và câu bằng chứng. Khía cạnh được tìm bằng từ khóa thuộc mười một nhóm. Cảm xúc dựa vào từ điển Hu và Liu, trong phạm vi năm từ, và chữ “not” sẽ đảo dấu. Số sao không được dùng, vì review năm sao vẫn có thể chê. Từ các bộ ba này, nhóm dựng hồ sơ.

## Slide 10. Users have interests, products have sentiment

*Khoảng 55 giây*

Hai hồ sơ này mang ý nghĩa khác nhau. Hồ sơ người dùng đo mức quan tâm, không đo cảm xúc: người hay chê camera vẫn là người để ý tới camera. Hồ sơ sản phẩm mới đo khen chê, và được kéo về không khi có ít review, để một lời khen duy nhất không biến sản phẩm thành hoàn hảo. Đây là một cặp thật trong dữ liệu demo: người dùng quan tâm tới bảo vệ và độ bền, sản phẩm được khen ở cả hai, nên điểm khớp khoảng 0,419. Hồ sơ này còn được đưa vào đồ thị.

## Slide 11. PPR reaches products through short graph paths

*Khoảng 60 giây*

Đồ thị có ba loại nút: người dùng, sản phẩm và khía cạnh. PPR giống một người đi dạo từ nút người dùng, thỉnh thoảng quay về điểm đầu. Theo đường màu đỏ, sản phẩm chỉ có một lượt mua vẫn được chạm tới. Rủi ro là mười một nút khía cạnh nối với hàng chục nghìn nút khác. Nhóm giảm trọng số bằng lambda và chỉ tính lời khen. Dù vậy, trên validation, thêm nút khía cạnh vẫn làm mức trùng với danh sách phổ biến tăng từ 4,2 lên 13,2 phần trăm. Giờ ta gộp ba điểm lại.

## Slide 12. Score fusion lets us isolate each component

*Khoảng 55 giây*

Ba điểm được đưa về cùng thang đo, rồi cộng với trọng số beta và gamma. Mỗi cặp cấu hình trả lời một câu hỏi: B so với A cho biết PPR đóng góp gì, C so với B cho biết nút khía cạnh thêm gì. Đáng chú ý là D phẩy: nó thay sở thích cá nhân bằng chất lượng trung bình, giống nhau cho mọi người. Đây chỉ là đối chứng, không thuộc hệ thống đề xuất. Đợt hai có B-new và E-new, cùng thiết kế nhưng trọng số chọn lại. Vậy chấm thế nào?

## Slide 13. Protocol: choose on validation, then test

*Khoảng 55 giây*

Mọi mô hình được chấm bằng cùng một bộ chấm, trên toàn bộ danh mục, và mọi tham số đều chọn trên validation. Đợt một chấm trên test 1, BPR-MF chỉ có ở tập này. Sau đó có phân tích bổ sung, nên test 1 không còn độc lập. Vì vậy ở đợt hai, nhóm chọn lại trọng số, đóng băng mười hai cặp so sánh, rồi chấm test 2 đúng một lần. Nhóm thưa hiếm khi lọt top 10, nên có thêm Recall@100. Lưu ý: chỉ so trong cùng một tập. Đây là kết quả chính.

## Slide 14. PPR improves overall ranking; aspect gains are not established

*Khoảng 75 giây*

Bảng bên trái là test 2. Thêm PPR, NDCG@10 toàn bộ của LightGCN tăng từ 0,0063 lên 0,0077, và nhóm dày cũng tăng. PPR vẫn giúp LightCCF nhưng ít hơn. Với khía cạnh, E-new kém B-new, kể cả khi so bổ sung với cùng beta; còn trên LightCCF, khác biệt chưa có ý nghĩa thống kê. Biểu đồ cho thấy lợi ích chung của PPR lặp lại ở cả hai tập test. Riêng sản phẩm thưa, mức tăng có ý nghĩa ở test 1, nhưng ở test 2 khoảng tin cậy chạm không, nên chưa đủ bằng chứng. Vậy khía cạnh còn giá trị ở đâu?

## Slide 15. Aspects do give readable explanations, within limits

*Khoảng 65 giây*

Opinion Mining tìm khía cạnh khá ổn định: F1 là 0,65 ở đợt một và 0,61 trên tập mới. Nhưng khi cần đúng cả cảm xúc, F1 chỉ còn 0,39 và 0,35. Với lời giải thích, trung bình hai người chấm là 71,7 phần trăm đúng cả hai tiêu chí, nhưng mẫu chỉ có ba mươi. Về giới hạn, beta bằng một từng giúp sản phẩm thưa trên test 1, nhưng đó là phân tích sau khi xem kết quả, và test 2 không lặp lại. Lời giải thích trên test 2 cũng chưa được chấm. Cuối cùng là kết luận.

## Slide 16. Conclusion and future work

*Khoảng 55 giây*

Tóm lại, lọc cộng tác gần như bỏ sót sản phẩm thưa. PPR cải thiện thứ hạng chung ở cả hai tập test, và vẫn giúp LightCCF dù ít hơn, nhưng lợi ích riêng cho sản phẩm thưa chưa được chứng minh. Khía cạnh chưa giúp xếp hạng, nhưng tạo được lời giải thích. Đóng góp chính của nhóm là cách đánh giá tách từng thành phần và kiểm chứng lại trên dữ liệu mới. Tiếp theo, nhóm muốn thử khía cạnh chi tiết hơn và thêm danh mục. Cảm ơn mọi người đã lắng nghe, nhóm xin nhận câu hỏi.
