# 5. Đánh giá

> Bản nháp phần Đánh giá của báo cáo, viết ngày 12/12/2026 từ lần chạy Kaggle cùng ngày (`results/kaggle_2026-12-12/`). Kết quả chấm lời giải thích (mục 5.6) do hai người trong nhóm chấm cùng ngày. Phân tích bổ sung (mục 5.5) lấy từ lần chạy Kaggle thứ hai cùng ngày (`results/kaggle_2026-12-12/bo_sung/`).

## 5.1. Thiết lập

**Dữ liệu.** Amazon Reviews 2023, danh mục Cell Phones & Accessories, chia theo thời gian (mục 1.3): train đến 21/1/2023, validation đến 27/2/2023, test đến 31/3/2023. Test có 11.650 người dùng được chấm. 4.718 người trong số đó mua ít nhất một sản phẩm thưa (1–5 tương tác trong dữ liệu học), tổng cộng 6.590 lượt. 7.388 người mua sản phẩm dày, tổng cộng 13.003 lượt.

**Cách chấm.** Mỗi mô hình xếp hạng toàn bộ 83.021 sản phẩm có trong train + val, bỏ những sản phẩm người dùng đã tương tác. Chỉ số chính là NDCG@10 và Recall@20. Với nhóm thưa, rất ít sản phẩm lọt được vào top-10, nên báo cáo thêm Recall@100, thứ hạng trung vị của sản phẩm đúng và số lượt trúng tuyệt đối. Kiểm định bằng bootstrap theo người dùng, 1.000 lần, khoảng tin cậy 95%.

**Chọn tham số.** BPR-MF và LightGCN được chọn trong 4 cấu hình mỗi loại, dừng sớm theo NDCG@10 validation. Kết quả chọn là LightGCN 3 lớp, lr 10⁻³, reg 10⁻⁴, 50 epoch, và BPR-MF lr 10⁻³, reg 10⁻⁵, 115 epoch. Trọng số gộp β, γ, λ, k của mỗi cấu hình A–E được chọn trên lưới 137 tổ hợp theo NDCG@10 toàn bộ của validation. Sau đó LightGCN và BPR-MF được học lại trên train + val với đúng số epoch đã chọn, hồ sơ khía cạnh và đồ thị được dựng lại trên train + val, rồi chấm test **một lần**.

**Tái lập.** Toàn bộ pipeline chạy trên GPU T4 của Kaggle trong 68 phút. Hai lần chạy độc lập cho ra cùng từng con số.

## 5.2. Kết quả chính

**Bảng 2. Kết quả trên tập test (NDCG@10 / Recall@20 / Recall@100)**

| Mô hình | Toàn bộ | Thưa (1–5) | Dày (> 5) | Trúng top-10, thưa | Thứ hạng trung vị, thưa |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0,0034 / 0,0086 / 0,0331 | 0,0000 / 0,0000 / 0,0000 | 0,0063 / 0,0177 / 0,0686 | 0 | 22.594 |
| BPR-MF | 0,0018 / 0,0047 / 0,0149 | 0,0000 / 0,0002 / 0,0007 | 0,0034 / 0,0096 / 0,0326 | 0 | 25.140 |
| A — LightGCN | 0,0086 / 0,0198 / 0,0535 | 0,0001 / 0,0008 / 0,0017 | 0,0170 / 0,0418 / 0,1129 | 1 | 9.752 |
| B — + PPR (λ = 0) | **0,0090** / 0,0205 / 0,0547 | 0,0002 / 0,0008 / 0,0025 | 0,0178 / 0,0433 / 0,1153 | 3 | 9.733 |
| C — + PPR có nút khía cạnh | 0,0089 / 0,0203 / 0,0545 | 0,0001 / 0,0006 / 0,0024 | 0,0176 / 0,0429 / 0,1147 | 2 | 9.748 |
| D — + S_Aspect | 0,0088 / 0,0194 / 0,0541 | 0,0001 / 0,0004 / 0,0019 | 0,0172 / 0,0418 / 0,1142 | 1 | 9.779 |
| D′ — + Q(i) | 0,0087 / 0,0197 / 0,0531 | 0,0001 / 0,0004 / 0,0017 | 0,0172 / 0,0418 / 0,1126 | 1 | 9.895 |
| E — Đề xuất | 0,0089 / 0,0200 / 0,0547 | 0,0001 / 0,0006 / 0,0022 | 0,0176 / 0,0428 / 0,1151 | 1 | 9.796 |
| E — chọn theo nhóm thưa (β = 1) | 0,0093 / 0,0210 / 0,0566 | 0,0005 / 0,0018 / 0,0049 | 0,0182 / 0,0441 / 0,1174 | 7 | 9.916 |

Tham số được chọn trên validation: B có β = 0,1; C có β = 0,1, λ = 0,1; D có γ = 0,1, k = 1; D′ có γ = 0,1, k = 3; E có β = γ = λ = 0,1, k = 1. Dòng cuối dùng tham số tốt nhất theo NDCG@10 của nhóm thưa trên validation (β = 1, γ = λ = 0,1, k = 1).

![Hình 1](../results/kaggle_2026-12-12/figures/hinh1_chenh_lech_test.png)

**Hình 1.** Chênh lệch giữa các cấu hình trên tập test. Chấm đặc là khoảng tin cậy 95% không chứa 0.

Có ba điều đọc được từ Bảng 2 và Hình 1:

- **LightGCN là baseline mạnh nhất, gấp 2,5 lần Popularity.** BPR-MF lại kém cả Popularity. Đường học của BPR-MF lên đỉnh rồi giảm, nên lý do không phải dừng sớm. Có lẽ dữ liệu quá thưa (trung bình khoảng 6 tương tác mỗi người dùng) để phân rã ma trận học được nếu không lan truyền qua nhiều bước.
- **Thêm PPR (B so với A) giúp ít nhưng chắc chắn.** NDCG@10 toàn bộ tăng 0,0004 (+4,5%), khoảng tin cậy [0,0001; 0,0006]. Ở nhóm thưa, Recall@100 cũng tăng có ý nghĩa: +0,0008, khoảng [0,0002; 0,0017].
- **Hai thành phần khía cạnh không giúp thêm.** C không hơn B, D không hơn A, và D không hơn D′ ở NDCG@10. E tốt hơn A (+0,0003, khoảng [0,0001; 0,0005]), nhưng E ngang B. Phần tốt hơn của E vì vậy đến từ PPR.

## 5.3. Trả lời các câu hỏi nghiên cứu

**RQ1: baseline trên sản phẩm thưa.** Mọi baseline gần như không gợi ý được sản phẩm thưa (giả thuyết H1 đúng). LightGCN chỉ trúng 1 trong 6.590 lượt mua sản phẩm thưa. Tuy vậy, thứ hạng trung vị của sản phẩm thưa đúng là 9.752 với LightGCN, so với 22.594 với Popularity. Nghĩa là LightGCN vẫn đẩy được sản phẩm thưa lên khá nhiều, chỉ là chưa tới top-10.

**RQ2: PPR trên đồ thị dị thể.** PPR không có nút khía cạnh cải thiện LightGCN ở cả nhóm dày lẫn nhóm thưa (H2 đúng một phần: mức cải thiện nhỏ nhưng có ý nghĩa). Lý do có lẽ là PPR ít thiên về sản phẩm phổ biến. Trên validation, top-20 của PPR λ = 0 chỉ trùng 4% với Popularity, còn LightGCN trùng 17%. Thêm nút khía cạnh thì ngược lại: λ = 0,1 làm mức trùng với Popularity tăng lên 13%, và lượt trúng nhóm thưa giảm theo λ (Hình 2). Mình đoán nút khía cạnh trở thành trạm trung chuyển. Sản phẩm nhiều review có nhiều cạnh nối tới khía cạnh với trọng số n⁺ lớn, nên bước ngẫu nhiên đi qua khía cạnh dễ dừng ở sản phẩm phổ biến. Vì vậy H3 bị bác bỏ.

**RQ3: tín hiệu khía cạnh.** Tín hiệu khía cạnh gần như không thêm thông tin ngoài CF và PPR. Ở nhóm thưa, D và D′ bằng nhau, cả hai cùng trúng 1 lượt, nên H6 không được xác nhận. Trên toàn bộ người dùng, Recall@100 của D hơn D′ một chút và có ý nghĩa (+0,0010, khoảng [0,0002; 0,0019]). Đây là dấu hiệu cá nhân hóa yếu ở top-100, chủ yếu nằm ở nhóm dày. Kết quả này khớp với phân tích AUC ở mục 4.3: Q(i), vốn không cá nhân hóa, phân biệt sản phẩm tốt hơn S_Aspect ở các phiên bản luật đã đo, và một phần tín hiệu của S_Aspect thực ra là khớp loại sản phẩm. Trên lưới validation, tăng γ làm giảm đều mọi chỉ số, và γ được chọn nằm ở biên dưới của lưới (0,1).

**RQ4: Opinion Mining.** Xem mục 4.2 và Bảng 1. Trên 70 review test, F1 phát hiện khía cạnh đạt 0,65 (P 0,61, R 0,70), nên H5 (P > R) bị bác bỏ.

## 5.4. Đánh đổi giữa độ chính xác chung và sản phẩm thưa

![Hình 2](../results/kaggle_2026-12-12/figures/hinh2_danh_doi_beta.png)

**Hình 2.** NDCG@10 toàn bộ và số lượt trúng nhóm thưa trên validation, theo trọng số PPR β.

Tăng β đổi độ chính xác chung lấy khả năng chạm tới sản phẩm thưa. Với B, β = 1 trúng 14 lượt nhóm thưa so với 4 của β = 0,1, đổi lại NDCG@10 toàn bộ giảm 9%. PPR đứng riêng trúng 22 lượt, gấp 11 lần LightGCN, nhưng NDCG@10 toàn bộ chỉ bằng 66%. Ở mọi β, đường C nằm dưới đường B: thêm nút khía cạnh làm giảm lượt trúng nhóm thưa.

Quy tắc chọn tham số theo NDCG@10 toàn bộ gần như phẳng ở vùng β nhỏ. β = 0,5 cho NDCG@10 toàn bộ bằng β = 0,1 ở bốn chữ số thập phân mà trúng gấp đôi ở nhóm thưa. Đây là quan sát sau khi xem kết quả, nên mình chỉ nêu trong phần thảo luận, không dùng để chọn lại tham số.

Trên test, E chọn theo nhóm thưa (β = 1) trúng 7 lượt so với 1 của LightGCN, và không làm giảm nhóm dày (NDCG@10 0,0182 so với 0,0170). Tuy vậy, trên validation, B với β = 1 (không có khía cạnh) còn trúng nhiều hơn E chọn theo nhóm thưa (14 so với 10). H4 vì vậy không đạt với E chọn theo cách mặc định. Mục 5.5 kiểm định cách chọn theo nhóm thưa.

## 5.5. Phân tích bổ sung: chọn trọng số theo nhóm thưa

Mục này chấm trên test ba cấu hình đã có tham số chọn trên validation nhưng chưa được kiểm định: E và B với tham số tốt nhất cho nhóm thưa (cả hai có β = 1, ký hiệu E\* và B\*), và PPR đứng riêng. Tham số giữ nguyên từ lần chạy chính, nhưng các cặp so sánh được chọn **sau khi đã xem kết quả test**, nên đây là phân tích bổ sung, không thay cho Bảng 2. Lần chạy này cho A, B, E khớp Bảng 2 tới sai số làm tròn của máy (lệch dưới 10⁻¹⁶).

**Bảng 4. Cấu hình chọn theo nhóm thưa, trên test**

| Cấu hình | NDCG@10 toàn bộ | Recall@100 thưa | Lượt trúng thưa (top-10) | NDCG@10 dày |
| --- | --- | --- | --- | --- |
| A: LightGCN | 0,0086 | 0,0017 | 1 | 0,0170 |
| B (β = 0,1) | 0,0090 | 0,0025 | 3 | 0,0178 |
| E (β = 0,1) | 0,0089 | 0,0022 | 1 | 0,0176 |
| **B\* (β = 1, λ = 0)** | **0,0094** | **0,0064** | **8** | 0,0180 |
| E\* (β = 1, có khía cạnh) | 0,0093 | 0,0049 | 7 | **0,0182** |
| PPR đứng riêng | 0,0061 | 0,0117 | 12 | 0,0113 |

![Hình 3](../results/kaggle_2026-12-12/figures/hinh3_bo_sung_beta_lon.png)

**Hình 3.** Chênh lệch trên test khi chọn β theo nhóm thưa, kèm khoảng tin cậy 95%.

**Tăng trọng số PPR giúp nhóm thưa mà không phải trả giá ở nhóm dày.** So với LightGCN, B\* tăng Recall@100 nhóm thưa thêm 0,0047, khoảng [0,0029; 0,0066], tức gần gấp 4 lần. NDCG@10 toàn bộ cũng tăng có ý nghĩa: +0,0007, khoảng [0,0000; 0,0015]. Ở nhóm dày, NDCG@10 không giảm, còn Recall@100 tăng có ý nghĩa. So với B (β = 0,1), B\* tốt hơn có ý nghĩa ở nhóm thưa với cả ba chỉ số. Nghĩa là trên dữ liệu này, quy tắc chọn theo NDCG@10 toàn bộ đã chọn β quá nhỏ: bề mặt NDCG@10 gần như phẳng nên quy tắc không phân biệt được β = 0,1 với β = 1.

**Thêm khía cạnh lại làm giảm phần cải thiện ở nhóm thưa.** E\* vẫn hơn LightGCN có ý nghĩa: Recall@100 thưa +0,0033, khoảng [0,0018; 0,0049]. Nhưng so trực tiếp với B\*, E\* kém hơn ở Recall@100 thưa (−0,0015, khoảng [−0,0025; −0,0005]), còn các chỉ số khác không khác biệt. Kết quả này khớp với Hình 2 trên validation: đường có nút khía cạnh luôn nằm dưới.

**PPR đứng riêng cho thấy giới hạn trên của hướng này.** Recall@100 nhóm thưa gần gấp 7 lần LightGCN (0,0117 so với 0,0017) và trúng 12 lượt, nhưng NDCG@10 nhóm dày chỉ bằng 2/3. PPR vì vậy chỉ nên làm một thành phần trong điểm gộp, không thay thế LightGCN.

**Mức trùng top-20 trên 2.000 người dùng test** khẳng định lại số trên validation. PPR λ = 0 chỉ trùng 5% với Popularity, còn LightGCN trùng 19%. Thêm nút khía cạnh (λ = 0,1) đẩy mức trùng với Popularity lên 15%, dù hai bản PPR vẫn trùng nhau 81%. Đây là bằng chứng thêm cho giải thích ở RQ2: nút khía cạnh kéo bước ngẫu nhiên về phía sản phẩm phổ biến.

**Kết luận cho H4.** Theo đúng định nghĩa đã đăng ký, H4 không đạt với E chọn theo NDCG@10 toàn bộ. Nếu chọn trọng số theo nhóm thưa thì E\* đạt cả hai vế của H4: hơn LightGCN có ý nghĩa ở nhóm thưa và không kém ở nhóm dày. Tuy vậy, phần cải thiện đến từ PPR trên đồ thị người dùng–sản phẩm; bỏ hẳn khía cạnh (B\*) còn tốt hơn. Kết luận này đến từ phân tích sau khi xem test, nên mình chỉ nêu là gợi ý cho lần làm tiếp: chọn β theo một mục tiêu có tính đến nhóm thưa, chứ không tuyên bố là kết quả chính. Test 2 sau đó không xác nhận lợi ích của B\* ở nhóm thưa (mục 5.8.6).

## 5.6. Lời giải thích

Nhóm đánh giá chất lượng lời giải thích bằng cách để hai người chấm độc lập 30 gợi ý trong demo (`gold/giai_thich/`, hướng dẫn chấm ở `HUONG_DAN_CHAM.md`). Mỗi gợi ý được đánh giá theo hai tiêu chí: (1) câu review của sản phẩm được gợi ý có thực sự khen đúng khía cạnh được nêu hay không; (2) câu review của người dùng có thực sự thể hiện sự quan tâm đến khía cạnh đó hay không. Tiêu chí thứ hai chấp nhận cả nhận xét tích cực và tiêu cực, vì người dùng thường xuyên phàn nàn về một khía cạnh vẫn cho thấy họ quan tâm đến khía cạnh đó.

**Bảng 5. Chấm lời giải thích (30 gợi ý, 2 người)**

| Tiêu chí | Người A | Người B | Trung bình | Đồng ý | Kappa |
| --- | --- | --- | --- | --- | --- |
| Câu bằng chứng khen đúng khía cạnh | 76,7% | 80,0% | 78,3% | 96,7% | 0,90 |
| Đúng khía cạnh người dùng quan tâm | 83,3% | 86,7% | 85,0% | 90,0% | 0,61 |
| **Đúng cả hai tiêu chí** | **70,0%** | **73,3%** | **71,7%** | 90,0% | 0,75 |

Tỷ lệ đúng cả hai tiêu chí là 71,7%, **vừa đạt mục tiêu 70%**. Mẫu chỉ có 30 gợi ý, nên khoảng dao động của con số này khá rộng, cỡ ±16 điểm phần trăm. Kappa cho tiêu chí thứ hai thấp hơn (0,61), vì người chấm phải tự quyết định một câu như "Camera cover comes off easily" có tính là quan tâm tới vừa vặn hay không.

**Lỗi tập trung ở khía cạnh Vừa vặn.** Vừa vặn chiếm 9 trên 30 gợi ý nhưng chỉ đúng 44%; các khía cạnh còn lại đúng 83%. Hai người chấm ghi chú lý do sai cho từng dòng. Gom các ghi chú này lại thì thấy các lỗi lặp lại cùng một kiểu, và đều trùng với các lỗi đã gặp khi chấm Opinion Mining ở mục 4.2:
- **Từ khóa đúng nhưng nghĩa khác.** "fit nicely in your purse" nói về kích thước khi mang theo, không phải tương thích với điện thoại. "3 ports at top end" chỉ mô tả sản phẩm.
- **Câu mô tả bị tính là lời khen.** "supports fast wireless charging if you use a super fast charging brick" có từ dương ("super", "fast") nhưng không khen sản phẩm.
- **Cụm tên phụ kiện lọt qua bộ lọc.** "screen saver" (miếng dán) bị tính vào Màn hình, và "the last photo" (ảnh đính kèm review) bị tính vào Camera. Bộ lọc mới chỉ có "screen protector" và "attached photo".
- **Một câu bằng chứng dùng cho nhiều người.** Cùng một sản phẩm được gợi ý cho nhiều người dùng, nên một câu bằng chứng sai làm sai nhiều dòng (các dòng 21 và 22 dùng chung một câu).

Kết quả cho thấy lời giải thích có thể cung cấp mối liên hệ dễ đọc giữa sở thích người dùng và đánh giá sản phẩm, nhưng độ tin cậy vẫn phụ thuộc vào chất lượng phát hiện khía cạnh và lựa chọn câu bằng chứng. Nhóm giữ nguyên kết quả chấm, không sửa luật sau khi xem các lỗi này, nhằm tránh làm thay đổi đánh giá đã thực hiện.

## 5.7. Giới hạn của phần đánh giá

- **Nhóm thưa có quá ít lượt trúng.** Mọi cấu hình chọn theo NDCG@10 toàn bộ chỉ trúng 1–3 lượt trong top-10, nên ΔNDCG@10 nhóm thưa gần như không kiểm định được. Recall@100 và thứ hạng trung vị là chỉ số chính cho nhóm này.
- **Một lần chia dữ liệu, một hạt giống ngẫu nhiên.** Kết quả lặp lại được, nhưng mình chưa đo độ dao động khi đổi hạt giống hoặc mốc thời gian. Thí nghiệm 2 đo phần này: độ dao động theo seed ở mục 5.8.2, một mốc thời gian mới ở mục 5.8.6.
- **Quy tắc chọn tham số chỉ nhìn NDCG@10 toàn bộ.** Ở test 1, mục 5.5 gợi ý quy tắc này chọn β quá nhỏ cho nhóm thưa, nhưng test 2 không xác nhận điều đó (mục 5.8.6). Hai chiến lược đặt mục tiêu nhóm thưa ở mục 5.8.3 đều chọn β ở mép lưới, nên cách chọn β cho nhóm thưa vẫn là câu hỏi mở.
- **Lưới tham số thô.** γ được chọn ở biên dưới (0,1). Lưới chưa thử γ nhỏ hơn, nên không loại trừ được việc một γ rất nhỏ giúp chút ít.
- **Không có metadata sản phẩm.** Demo và lời giải thích hiển thị mã ASIN thay vì tên sản phẩm.

## 5.8. Thí nghiệm 2: kiểm chứng trên test 2 (tháng 4/2023)

> Khung mục này dựng trước khi chạy test 2 và được điền dần khi từng việc xong; số liệu lấy từ `results/thi_nghiem_2/`.

### 5.8.1. Vì sao cần thêm một tập test

Test 1 đã được dùng hai lần (mục 5.2 và mục 5.5), nên mọi lựa chọn làm sau khi xem test 1 không còn được kiểm chứng độc lập. Thí nghiệm 2 dùng một tập test mới, tháng 4/2023, mà chưa ai nhìn. Mọi lựa chọn (cách chọn β, phiên bản luật, biến thể hồ sơ, β theo nhóm người dùng) được làm trên validation cũ và ghi vào giao thức `results/thi_nghiem_2/giao_thuc.md` trước khi chạy test 2 đúng một lần.

Test 2 có 3.206 người dùng được chấm và 7.420 lượt mua mới, trong đó 1.695 lượt vào sản phẩm thưa, 3.578 lượt vào sản phẩm dày, và 2.147 lượt vào sản phẩm chưa từng xuất hiện nên không chấm được (`results/thi_nghiem_2/stats_test2.json`). Dữ liệu tháng 4/2023 bị thu thập thiếu, nên test 2 nhỏ hơn test 1 khoảng 3,5 lần và khoảng tin cậy sẽ rộng hơn. Test 2 dùng để xác nhận hoặc bác bỏ kết luận, không dùng để so con số tuyệt đối với test 1.

### 5.8.2. Độ ổn định theo seed (R03)

Trong hệ thống, chỉ phần học LightGCN phụ thuộc seed (khởi tạo embedding và lấy mẫu âm); Opinion Mining, hồ sơ khía cạnh và PPR là tất định. Nhóm học lại LightGCN với ba seed 0, 1, 2, giữ nguyên cấu hình đã chọn và tham số của A, B, B\*, E, E\*, rồi chấm lại trên validation và test 1. Epoch tốt nhất của ba seed lần lượt là 50, 60, 85, mỗi seed mất 6,4; 7,2; 9,1 phút trên GPU Tesla T4 (`results/thi_nghiem_2/tn2_val/lightgcn_val_seeds.csv`).

**Bảng 6. Trung bình ± độ lệch chuẩn qua 3 seed**

| Giai đoạn | Cấu hình | NDCG@10 | Recall@20 | Recall@100 | Recall@100 thưa | NDCG@10 dày | Lượt trúng thưa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | A: LightGCN | 0,0085 ± 0,0001 | 0,0187 ± 0,0007 | 0,0486 ± 0,0008 | 0,0047 ± 0,0009 | 0,0171 ± 0,0003 | 3,7 ± 1,5 |
| Validation | B (β = 0,1) | 0,0088 ± 0,0002 | 0,0192 ± 0,0005 | 0,0498 ± 0,0008 | 0,0049 ± 0,0011 | 0,0176 ± 0,0003 | 5,0 ± 1,0 |
| Validation | **B\* (β = 1)** | 0,0078 ± 0,0003 | 0,0188 ± 0,0003 | 0,0523 ± 0,0001 | 0,0094 ± 0,0003 | 0,0150 ± 0,0006 | 14,7 ± 0,6 |
| Validation | E (β = 0,1) | 0,0087 ± 0,0001 | 0,0192 ± 0,0006 | 0,0495 ± 0,0002 | 0,0049 ± 0,0010 | 0,0174 ± 0,0002 | 4,0 ± 1,0 |
| Validation | **E\* (β = 1)** | 0,0080 ± 0,0003 | 0,0190 ± 0,0002 | 0,0522 ± 0,0002 | 0,0080 ± 0,0008 | 0,0158 ± 0,0007 | 10,3 ± 0,6 |
| Test 1 | A: LightGCN | 0,0088 ± 0,0001 | 0,0203 ± 0,0004 | 0,0540 ± 0,0005 | 0,0018 ± 0,0002 | 0,0173 ± 0,0003 | 2,3 ± 1,5 |
| Test 1 | B (β = 0,1) | 0,0091 ± 0,0000 | 0,0209 ± 0,0005 | 0,0554 ± 0,0006 | 0,0025 ± 0,0003 | 0,0178 ± 0,0001 | 2,7 ± 0,6 |
| Test 1 | **B\* (β = 1)** | 0,0093 ± 0,0002 | 0,0212 ± 0,0004 | 0,0574 ± 0,0007 | 0,0061 ± 0,0005 | 0,0179 ± 0,0003 | 8,0 ± 0,0 |
| Test 1 | E (β = 0,1) | 0,0090 ± 0,0001 | 0,0203 ± 0,0003 | 0,0550 ± 0,0003 | 0,0021 ± 0,0003 | 0,0176 ± 0,0001 | 2,0 ± 1,0 |
| Test 1 | **E\* (β = 1)** | 0,0093 ± 0,0001 | 0,0212 ± 0,0004 | 0,0571 ± 0,0011 | 0,0043 ± 0,0005 | 0,0181 ± 0,0002 | 7,0 ± 0,0 |

Nguồn: `results/thi_nghiem_2/tn2_val/on_dinh_seed_tong_hop.csv`.

**Ba seed cho kết quả gần như trùng nhau.** Độ lệch chuẩn tương đối của NDCG@10 toàn bộ từ 0,5% đến 4,1% tùy cấu hình; các chỉ số chính đều nằm trong khoảng ±0,0003. Các khác biệt có ý nghĩa ở mục 5.2–5.5 (B\* và E\* hơn A ở Recall@100 nhóm thưa; B và E hơn A ở NDCG@10 toàn bộ) đều lặp lại ở cả ba seed. Chỉ những cặp vốn đã ngang nhau mới đổi chỗ thứ hạng: B và E trên validation, B\* và E\* trên test 1; cả hai lần, chênh lệch NDCG@10 toàn bộ đều nhỏ hơn độ lệch chuẩn (0,0001 so với 0,0002). Ở test 1, với B\* và E\*, lượt trúng nhóm thưa giống hệt nhau ở cả ba seed (8,0 ± 0,0 và 7,0 ± 0,0), còn A và E dao động 1–4 lượt.

**Recall@100 nhóm thưa dao động tương đối rộng hơn** (8–22% theo độ lệch chuẩn), vì nhóm này chỉ có vài lượt trúng mỗi lần chấm. Dù vậy, chênh lệch giữa B\* và A ở test 1 vẫn lớn hơn nhiều so với dao động seed: 0,0061 ± 0,0005 so với 0,0018 ± 0,0002, chênh 0,0042 tức khoảng 8 lần độ lệch chuẩn gộp. Kết luận của mục 5.5 rằng B\* hơn E\* ở Recall@100 nhóm thưa cũng giữ nguyên ở cả ba seed (B\* 0,0055–0,0064 so với E\* 0,0040–0,0049).

Vì vậy độ dao động theo seed không đổi kết luận nào của phần đánh giá, và nhỏ hơn khoảng tin cậy bootstrap ở mục 5.2. Giới hạn ở mục 5.7 về "một hạt giống ngẫu nhiên" được trả lời ở đây cho phần học LightGCN; thay đổi mốc thời gian và bootstrap vẫn là hai nguồn dao động riêng, chưa gộp vào bảng này.

### 5.8.3. Chọn β: ba chiến lược (R02)

Ba chiến lược được so trên validation (3 seed LightGCN, trung bình trước khi so), cùng lưới β ∈ {0,1; 0,3; 0,5; 1; 2; 4} với λ = 0; β = 0 là A. Quy tắc hòa là chọn β nhỏ hơn. Với chiến lược (c), α = 0,5 và công thức J = α · NDCG@10_dày / NDCG@10_dày(A) + (1 − α) · Recall@100_thưa / Recall@100_thưa(A) đã ghi trong giao thức trước khi tính.

**Bảng 7. Ba chiến lược chọn β trên validation (trung bình 3 seed)**

| Chiến lược | β chọn | NDCG@10 toàn bộ | NDCG@10 dày | Recall@100 thưa | Lượt trúng thưa | E-new theo cùng chiến lược |
| --- | --- | --- | --- | --- | --- | --- |
| (a) NDCG@10 toàn bộ | **0,3** | **0,0088** | 0,0175 | 0,0071 | 7,0 | β 0,1 · γ 0,1 · λ 0,1 · k 1 |
| (b) Recall@100 nhóm thưa | 4 | 0,0061 | 0,0115 | **0,0134** | **21,3** | β 4 · γ 0,1 · λ 0,1 · k 1 |
| (c) J, α = 0,5 | 4 | 0,0061 | 0,0115 | **0,0134** | **21,3** | β 4 · γ 0,1 · λ 0,1 · k 1 |

![Hình 4](../results/thi_nghiem_2/r02_chon_beta/hinh_beta.png)

**Hình 4.** Ba chiến lược chọn β trên validation. Mỗi khung là đường β theo tiêu chí tương ứng của B (LightGCN + PPR, λ = 0); vòng tròn đánh dấu β mỗi chiến lược chọn. Nguồn: `results/thi_nghiem_2/r02_chon_beta/`.

**Nhóm chọn chiến lược (a), β = 0,3.** Điểm cực đại nằm trong lưới nên không phải suy đoán ngoài mép: so với A, β = 0,3 tăng Recall@100 nhóm thưa 52% (0,0071 so với 0,0047) và tăng nhẹ NDCG@10 nhóm dày (0,0175 so với 0,0171). Hạn chế cần ghi rõ: đỉnh giữa β = 0,1 và β = 0,3 rất phẳng (NDCG@10 toàn bộ 0,008802 so với 0,008825); tính riêng từng seed thì seed 0 chọn 0,1 còn seed 1 và 2 chọn 0,3, nên β = 0,3 không tách được khỏi 0,1 bằng dữ liệu validation. Giá trị 0,3 chỉ là kết quả của quy tắc trung bình 3 seed đã đăng ký trước.

**Chiến lược đặt mục tiêu nhóm thưa đều dừng ở mép lưới.** (b) chọn β = 4, nơi Recall@100 nhóm thưa gần gấp 3 lần A (0,0134) và vượt top-10 thưa 21 lượt thay vì 4, nhưng NDCG@10 nhóm dày giảm 33% (0,0171 xuống 0,0115). Đường Recall@100 nhóm thưa vẫn tăng tiếp ở β = 4 (PPR đứng riêng còn cao hơn), nên lưới chưa xác định được điểm tối ưu cho mục tiêu này.

**J với α = 0,5 trên thực tế trùng (b).** Vì J chuẩn hóa theo tỷ lệ với A, ở β = 4 thành phần nhóm dày chỉ còn 0,67 trong khi thành phần nhóm thưa là 2,88; tăng Recall@100 thưa gần 3 lần đóng góp nhiều hơn mất 33% NDCG@10 dày rất nhiều. Nói cách khác, tiêu chí "cân bằng" không cân bằng trên thang hai chỉ số này. α được chốt trước khi xem lưới nên mình không đổi; đây là nhận xét về cách chuẩn hóa, không ảnh hưởng lựa chọn (a).

Theo giao thức, chiến lược (a) cho β = 0,3 với B-new (λ = 0) và β = 0,1, γ = 0,1, λ = 0,1, k = 1 với E-new. Kết quả này cũng làm B-adapt của mục 5.8.4 đủ điều kiện đăng ký trước (15/20 lần chia đôi người dùng), nên test 2 chấm thêm B-adapt với β theo nhóm ≤ 3 / 4–5 / ≥ 6 là 0 / 0,1 / 0,3.

### 5.8.4. β theo độ thưa của người dùng (R07)

Người dùng được chia thành ba nhóm theo số tương tác trong dữ liệu học: ≤ 3, 4–5 và ≥ 6 (3.478, 4.075 và 4.483 người được chấm trên validation). Với mỗi chiến lược chọn β, nhóm chọn β riêng cho từng nhóm người dùng rồi so với một β chung bằng 20 lần chia đôi người dùng validation: chọn trên một nửa, chấm trên nửa kia (`results/thi_nghiem_2/r07_beta_theo_nhom/`).

| Chiến lược | β cho nhóm ≤ 3 / 4–5 / ≥ 6 | β chung | Số lần β theo nhóm hơn (trên 20) |
| --- | --- | --- | --- |
| NDCG@10 toàn bộ | 0 / 0,1 / 0,3 | 0,3 | 15 |
| Recall@100 nhóm thưa | 4 / 4 / 4 | 4 | 0 |
| Mục tiêu kết hợp J | 4 / 4 / 4 | 4 | 0 |

β theo nhóm chỉ có ích khi chọn theo NDCG@10 toàn bộ, và mức lợi rất nhỏ (khoảng 1% NDCG@10, vừa chạm ngưỡng đăng ký trước là 15/20 lần chia). Khi mục tiêu là nhóm thưa, mọi nhóm người dùng đều muốn β lớn nhất trong lưới, nên chia nhóm không thêm gì.

Kết quả này đi ngược giả định ban đầu của nhóm là người dùng ít tương tác cần nhiều PPR hơn. Theo NDCG@10 toàn bộ, nhóm ≤ 3 tương tác không được lợi gì từ PPR (NDCG@10 giảm đều từ 0,0081 khi tăng β), còn nhóm ≥ 6 được lợi nhiều nhất (từ 0,0085 lên 0,0093 ở β = 0,3). Mình đoán người dùng có ít tương tác chỉ có vài cạnh trong đồ thị, nên bước đi ngẫu nhiên từ họ nhanh chóng trôi về sản phẩm phổ biến. Ngược lại, nhóm ≥ 6 gần như không trúng sản phẩm thưa khi chỉ dùng LightGCN (Recall@100 nhóm thưa 0,0006), và PPR kéo con số này lên rõ.

Hai quy tắc được sửa trước khi xem kết quả theo nhóm. Một là ranh giới nhóm: ranh giới phân vị 33/67 đăng ký trước bị suy biến vì số tương tác dồn ở 5. Hai là cách chuẩn hóa J: J được chuẩn hóa bằng giá trị của A trên toàn bộ validation, vì trong một nửa dữ liệu A có lúc không trúng sản phẩm thưa nào. Cả hai đều được ghi trong giao thức.

### 5.8.5. Opinion Mining trên tập gold mới G2 (R05)

Kế hoạch ban đầu là so luật v3 với luật v4 và với một mô hình LLM few-shot trên tập gold mới G2. Hai việc này (R04, R11) dừng ngày 21/12/2026 vì thiếu thời gian, nên không có luật v4 và không có phép so với LLM (giao thức, mục 4 và 6). Thay vào đó, nhóm chấm **luật v3 đã đóng băng** một lần trên G2, để xem F1 0,65 của mục 4.2 có lặp lại trên dữ liệu mới không.

G2 gồm 60 review mới (12 review mỗi mức sao), không trùng tập gold của đợt 1. Một thành viên gán cả 60 review. Người gán thứ hai cho 30 review chung là Claude (trợ lý AI), không phải người: Claude gán theo cùng hướng dẫn, không xem nhãn của người gán thứ nhất và không xem kết quả của máy. Vì vậy kappa ở đây đo độ đồng ý giữa người và Claude, và không so trực tiếp được với kappa giữa hai người ở đợt 1. Nhãn dùng để chấm là nhãn của người gán, không qua bước thống nhất.

**Kết quả lặp lại gần như đợt 1, nhưng không còn chắc vượt mục tiêu 0,6.**
- F1 phát hiện khía cạnh trên G2 là 0,61 (P 0,59, R 0,64), khoảng tin cậy 95% [0,54; 0,68]. Con số này so với 0,65 [0,57; 0,72] trên test của đợt 1; hiệu −0,04 [−0,13; 0,07] không phân biệt được với 0.
- F1 bộ (khía cạnh, cảm xúc) là 0,35 [0,27; 0,43], so với 0,39. Macro-F1 cảm xúc là 0,44, so với 0,45.
- Precision vẫn thấp hơn recall, như ở đợt 1.
- Cận dưới của khoảng tin cậy (0,54) nằm dưới 0,6, nên chưa thể nói luật v3 vượt mục tiêu trên dữ liệu mới.

Khoảng tin cậy tính bằng bootstrap 1.000 lần theo review (`scripts/20_bootstrap_gold_f1.py`).

**Lỗi lặp lại đúng hai kiểu đã gặp ở mục 4.2.** Trong 135 lỗi có 56 lỗi thừa, 45 lỗi bỏ sót và 34 lỗi sai cảm xúc.
- *Từ khóa chung.* Màn hình và Camera gây 21 trên 56 lỗi thừa: máy gán Màn hình 16 lần nhưng chỉ 1 lần đúng, và gán Camera 6 lần trong khi gold không có lần nào. Phần lớn là chữ "screen" trong review miếng dán và ốp ("saved my screen", "the corners don't sit tight on the screen"), không nói về chất lượng màn hình.
- *Khía cạnh ẩn.* Recall thấp nhất ở Lắp đặt (0,40) và Thiết kế (0,52), vì người viết thường diễn đạt gián tiếp.
- Pin vẫn là khía cạnh tốt nhất (F1 0,83, recall 1,00).

Luật không được sửa sau khi chấm.

Kappa giữa người gán và Claude trên 30 review (330 ô) là 0,76 cho phát hiện khía cạnh và 0,74 cho nhãn đầy đủ; hai bên đồng ý ở 91,2% số ô.

Nguồn: `results/thi_nghiem_2/r05_gold_g2/` (gồm `ket_qua_v3_g2.json` và `bootstrap_f1.json`) và `gold/g2/loi_test.csv`.

### 5.8.6. Kết quả trên test 2 (R10)

Test 2 được chạy đúng một lần ngày 22/12/2026, từ commit đóng băng giao thức, với mọi tham số lấy từ `results/thi_nghiem_2/tham_so_chot.json`. Một lần chạy trước đó dừng ở bước kiểm tra gói dữ liệu, trước khi đọc test 2, nên không có số nào bị xem trước. Ngoài A, B, E, PPR và Popularity của đợt 1, test 2 chấm thêm B-new và E-new (chiến lược (a), mục 5.8.3), B-adapt (mục 5.8.4), B\* (đăng ký để kiểm chứng mục 5.5), hai baseline năm 2025 là LightCCF và CAGED, và nhánh gộp trên LightCCF. Kết quả lưu ở `results/thi_nghiem_2/tn2_test/`.

**Bảng 8. Kết quả trên test 2**

| Mô hình | NDCG@10 toàn bộ | Recall@100 toàn bộ | NDCG@10 dày | Recall@100 thưa | Trúng top-10, thưa | Thứ hạng trung vị, thưa |
| --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0,0016 | 0,0199 | 0,0027 | 0,0000 | 0 | 24.453 |
| CAGED | 0,0063 | 0,0473 | 0,0114 | 0,0032 | 1 | 7.937 |
| LightCCF | 0,0087 | 0,0624 | 0,0165 | 0,0056 | 0 | 5.409 |
| PPR đứng riêng | 0,0064 | 0,0429 | 0,0111 | 0,0052 | 2 | 11.981 |
| A: LightGCN | 0,0063 | 0,0472 | 0,0113 | 0,0032 | 1 | 7.977 |
| B (β = 0,1) | 0,0073 | 0,0485 | 0,0128 | 0,0041 | 1 | 7.974 |
| B-new (β = 0,3) | 0,0077 | 0,0524 | 0,0132 | 0,0041 | 2 | 7.970 |
| B-adapt | 0,0076 | 0,0507 | 0,0131 | 0,0041 | 2 | 7.970 |
| B\* (β = 1) | 0,0077 | 0,0535 | 0,0134 | 0,0027 | 2 | 8.017 |
| E-new | 0,0066 | 0,0483 | 0,0117 | 0,0041 | 1 | 8.073 |
| LCCF-B: LightCCF + PPR | **0,0093** | **0,0637** | **0,0171** | **0,0064** | 1 | 5.434 |
| LCCF-E: LightCCF + PPR + khía cạnh | 0,0091 | 0,0630 | 0,0168 | 0,0060 | 1 | 5.470 |

Nguồn: `results/thi_nghiem_2/tn2_test/bang_test2.csv`, có thêm Recall@20 và các cấu hình D-new, Q-new, LCCF-D, LCCF-Q. Chữ đậm là giá trị cao nhất của bốn cột chỉ số đầu.

**Bảng 9. Kết luận của đợt 1 khi kiểm chứng trên test 2** (bootstrap 1.000 lần theo người dùng, khoảng tin cậy 95%)

| Kết luận của đợt 1 | Cặp so sánh trên test 2 | Chênh lệch [khoảng tin cậy] | Kết quả |
| --- | --- | --- | --- |
| PPR tăng NDCG@10 toàn bộ (mục 5.2) | B-new − A | +0,0015 [0,0006; 0,0024] | **Xác nhận** |
| PPR tăng Recall@100 nhóm thưa (mục 5.2) | B-new − A | +0,0008 [0,0000; 0,0024] | Chưa đủ bằng chứng |
| Khía cạnh không giúp thêm ngoài PPR (mục 5.2) | E-new − B-new, NDCG@10 | −0,0011 [−0,0018; −0,0005] | **Xác nhận**, E-new còn kém hơn |
| S_Aspect hơn Q(i) ở Recall@100 toàn bộ (RQ3) | D-new − Q-new | +0,0008 [−0,0008; 0,0028] | Không lặp lại |
| B\* hơn A ở Recall@100 nhóm thưa (mục 5.5) | B\* − A | −0,0005 [−0,0032; 0,0022] | **Không lặp lại** |
| B\* hơn A ở NDCG@10 toàn bộ (mục 5.5) | B\* − A | +0,0015 [0,0004; 0,0026] | Xác nhận |

Nguồn: `results/thi_nghiem_2/tn2_test/bootstrap_test2.csv`.

**PPR cải thiện độ chính xác chung, cả trên một tháng dữ liệu mới.** B-new hơn A 24% ở NDCG@10 toàn bộ, và Recall@100 toàn bộ cũng tăng có ý nghĩa (+0,0052, khoảng [0,0029; 0,0082]). Đây là kết luận vững nhất của đề tài: nó đúng trên test 1, trên ba seed (mục 5.8.2) và trên test 2. β = 0,3 do chiến lược (a) chọn hơn β = 0,1 cũ ở Recall@100 toàn bộ (B-new − B: +0,0039, khoảng [0,0021; 0,0061]); ở NDCG@10 thì chưa phân biệt được.

**Nhóm thưa gần như không kiểm định được trên test 2.** Với 1.231 người dùng mua sản phẩm thưa, mọi cấu hình chỉ trúng 0–2 lượt trong top-10. Sáu cấu hình B, B-new, B-adapt, E-new, D-new, Q-new có cùng Recall@100 nhóm thưa (0,0041), và không cặp nào có khác biệt có ý nghĩa ở nhóm thưa. Theo giao thức, các ô này ghi là "chưa đủ bằng chứng", không phải "không khác nhau".

**Kết luận của mục 5.5 không được xác nhận.** Ở test 1, B\* có Recall@100 nhóm thưa gần gấp 4 lần A. Ở test 2, con số này của B\* là 0,0027, còn thấp hơn A (0,0032). β = 1 được chọn theo một tiêu chí đặt ra sau khi đã xem test 1, và đây chính là trường hợp test 2 được dựng ra để kiểm tra. Vì vậy nhóm coi lợi ích của B\* ở nhóm thưa là chưa được chứng minh; phần còn lại của B\* (hơn A ở NDCG@10 toàn bộ) chỉ ngang B-new. β theo nhóm người dùng cũng không giúp: B-adapt kém B-new ở Recall@100 toàn bộ (−0,0018, khoảng [−0,0032; −0,0005]).

**Tín hiệu khía cạnh làm giảm chất lượng xếp hạng.** E-new kém B-new có ý nghĩa ở cả NDCG@10 và Recall@100 toàn bộ (−0,0041, khoảng [−0,0067; −0,0019]), còn D-new không khác Q-new. Ở đợt 1, E chỉ ngang B; test 2 cho thấy rõ hơn rằng thêm S_Aspect vào điểm gộp có hại. Trong hệ thống, khía cạnh vì vậy chỉ còn vai trò tạo lời giải thích (mục 5.6 và 5.8.7).

**Baseline năm 2025.** LightCCF mạnh nhất trong các mô hình đứng riêng. B-new chưa phân biệt được với LightCCF ở NDCG@10 (−0,0010, khoảng [−0,0027; 0,0006]) nhưng kém rõ ở Recall@100 (−0,0099, khoảng [−0,0162; −0,0039]). LightCCF đưa sản phẩm thưa đúng lên thứ hạng trung vị 5.409, so với 7.977 của LightGCN, nhưng không trúng lượt nào trong top-10 nhóm thưa. CAGED gần trùng LightGCN ở mọi chỉ số, nên B-new hơn CAGED gần đúng bằng mức hơn A (NDCG@10 +0,0014, khoảng [0,0006; 0,0024]).

**Gộp PPR và khía cạnh vào LightCCF (RQ5).** Nhánh này dùng cùng công thức gộp và chỉ thay điểm của backbone (giao thức, mục 10). PPR vẫn tăng NDCG@10 trên LightCCF (LCCF-B − LightCCF: +0,0005, khoảng [0,0002; 0,0010]), và LCCF-B có NDCG@10 cao nhất trong mọi cấu hình (0,0093). Tuy vậy, mức tăng chỉ bằng khoảng một phần ba mức tăng trên LightGCN. Hiệu của hai hiệu âm có ý nghĩa ở cả NDCG@10 (−0,0010, khoảng [−0,0018; −0,0001]) và Recall@100 (−0,0039, khoảng [−0,0070; −0,0010]), đúng như dự đoán ghi trước: một phần lợi ích của PPR ở đợt 1 là bù cho điểm yếu của LightGCN. Khía cạnh không giúp ở nhánh nào: LCCF-E không khác LCCF-B, và LCCF-D không khác LCCF-Q. Mức hại của khía cạnh nhỏ hơn trên LightCCF (hiệu của hai hiệu ở NDCG@10 là +0,0009, khoảng [0,0003; 0,0017]). Nguồn: `bootstrap_hieu_hai_hieu_test2.csv`.

**Giới hạn.** Test 2 nhỏ hơn test 1 (3.206 so với 11.650 người dùng). Nhóm kiểm định 12 cặp và 2 hiệu của hai hiệu mà không hiệu chỉnh cho nhiều phép so sánh. Vì vậy các kết luận "xác nhận" ở trên chỉ dựa vào NDCG@10 và Recall@100 nhóm toàn bộ, là các chỉ số chính đã ghi trước. Mức trùng top-20 với Popularity giữ đúng thứ tự của đợt 1: LightGCN 16%, PPR λ = 0 8%, PPR λ = 0,1 22% (`trung_top20_pop.json`).

### 5.8.7. Lời giải thích trên test 2 (R09)

Bộ chấm gồm 60 lời giải thích của E-new trên test 2, chấm theo cùng hướng dẫn với mục 5.6. Lời giải thích được sinh như đợt 1, không qua bộ lọc nào, vì R08 dừng ngày 21/12/2026 (giao thức, mục 7).

Kế hoạch ban đầu là hai người chấm. Vì sát hạn nộp, bản chấm A do Claude (trợ lý AI) làm thay một thành viên; bản B do một thành viên chấm. Claude chốt nhãn trước khi xem bản B, và không nhãn nào bị sửa sau khi so. Vì vậy kappa dưới đây đo độ đồng ý giữa người và Claude, không so trực tiếp được với kappa giữa hai người ở Bảng 5.

**Bảng 10. Chấm lời giải thích trên test 2 (60 gợi ý, 1 người và Claude)**

| Tiêu chí | A (Claude) | B (người) | Trung bình | Đồng ý | Kappa |
| --- | --- | --- | --- | --- | --- |
| Câu bằng chứng khen đúng khía cạnh | 71,7% | 71,7% | 71,7% | 96,7% | 0,92 |
| Đúng khía cạnh người dùng quan tâm | 78,3% | 85,0% | 81,7% | 93,3% | 0,78 |
| **Đúng cả hai tiêu chí** | **58,3%** | **61,7%** | **60,0%** | 96,7% | 0,93 |

**Tỷ lệ đúng là 60,0%, không đạt mục tiêu 70%.** Con số này thấp hơn 71,7% của đợt 1, nhưng cả hai mẫu đều nhỏ (sai số khoảng ±12 điểm phần trăm ở đây và ±16 ở đợt 1), nên chưa thể kết luận chất lượng đã giảm. Kết luận hợp lý là mức 71,7% của đợt 1 chưa được xác nhận trên dữ liệu mới. Riêng bản chấm của người cũng cho 61,7%, nên kết luận không phụ thuộc vào việc dùng Claude.

**Lỗi không còn tập trung ở Vừa vặn.** Khía cạnh này đúng cả 5 trên 5 dòng, trong khi đợt 1 chỉ đúng 44%. Lần này lỗi nằm ở các khía cạnh khác; số dòng mỗi khía cạnh rất ít nên chỉ nên xem là gợi ý:
- **Bảo vệ (25%, 8 dòng) và Độ bám (20%, 5 dòng).** Câu bằng chứng khen chung ("Overall, great power banks") hoặc là câu chê ("the fit is poor, leaving sharp edges sticking out"). "Hold up well" nói về độ bền nhưng bị tính là độ bám.
- **Pin (56%, 8 dòng).** Câu mô tả "supports fast wireless charging if you use a super fast charging brick" bị tính là lời khen ở cả 3 dòng dùng nó, đúng kiểu lỗi đã gặp ở mục 5.6.
- **Camera và Hiệu năng (0%, mỗi khía cạnh 3 dòng).** "Nice camera cover" khen nắp che chứ không khen camera; "Went on fast and bubble free" nói về lắp đặt chứ không nói về tốc độ.

Giá / Giá trị (7 dòng) đúng hết, Lắp đặt (12 dòng) đúng 79%.

Nguồn: `results/thi_nghiem_2/r09_giai_thich_test2/` và `gold/giai_thich/test2/`.
