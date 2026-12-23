# 2. Motivation

> Rút gọn ngày 23/12/2026 từ bản nháp 12/12. Nguồn số liệu: dữ liệu học của test 1 (`results/thi_nghiem_2/r12_baseline_2025/caged_test1_run.json`), độ phủ hồ sơ khía cạnh (`results/kaggle_2026-12-12/manifest.json`, mục `stage_test`), baseline trên test 1 (`results/kaggle_2026-12-12/bang2_test.csv`, `REPORT.md`). Giả thuyết H1–H6 chép từ mục 10.1 của `docs/DE_XUAT_BTL_AspectRec.md`; dự đoán cho RQ5 chép từ mục 10 của `results/thi_nghiem_2/giao_thuc.md`.

## 2.1. Sản phẩm thưa là phần lớn danh mục, nhưng lọc cộng tác bỏ qua chúng

Trong dữ liệu học của test 1 có 83.021 sản phẩm, và 85,9% trong số đó chỉ có 1–5 lượt tương tác. Ở phía người dùng, khoảng 40% số người dùng được chấm trong test 1 có mua ít nhất một sản phẩm thưa (số lượt mua theo nhóm ở mục 1.3). Một hệ gợi ý không chạm được tới nhóm này sẽ chỉ xoay quanh một nhóm nhỏ sản phẩm quen thuộc.

Lọc cộng tác học sở thích từ việc ai mua gì, nên sản phẩm chỉ có một hai lượt mua có rất ít tín hiệu để học. Trên test 1, cả ba baseline đều xác nhận điều này:

| Baseline | NDCG@10, nhóm dày | NDCG@10, nhóm thưa | Trúng top-10, nhóm thưa (trên 6.590 lượt) |
| --- | --- | --- | --- |
| Popularity | 0,0063 | 0,0000 | 0 |
| BPR-MF | 0,0034 | 0,0000 | 0 |
| LightGCN | 0,0170 | 0,0001 | 1 |

LightGCN đưa sản phẩm thưa đúng lên thứ hạng trung vị 9.752 trên 83.021, tốt hơn nhiều so với Popularity (22.594), nhưng còn rất xa top-10.

## 2.2. Review, đồ thị và lời giải thích

**Review.** Review cho biết điều lượt mua không có: người dùng quan tâm gì (pin, độ bền, độ vừa vặn…) và sản phẩm được khen hay chê ở điểm nào. Thông tin này phủ rộng: trong dữ liệu học của test 1, 82% sản phẩm và 95% người dùng có hồ sơ khía cạnh dựng từ review. Nhưng một sản phẩm được khen nhiều có thể được gợi ý chỉ vì nó tốt nói chung, không vì nó khớp với người dùng. Phép đo AUC trên validation ở mục 4.3 cho thấy, ở nhóm thưa, chất lượng chung Q(i) còn phân biệt sản phẩm đúng tốt hơn điểm khớp khía cạnh, nên đề tài tách hai phần này bằng cấu hình đối chứng D′ (mục 4.5).

**Đồ thị.** Personalized PageRank lan truyền mức liên quan từ người dùng qua nhiều bước: một sản phẩm thưa chỉ cần nối với một người dùng "gần" là đã nhận được điểm. Khi thêm nút khía cạnh, sản phẩm thưa còn được nối gián tiếp qua những khía cạnh người dùng quan tâm.

**Lời giải thích.** Người dùng tin gợi ý hơn khi biết lý do. Opinion Mining cho sẵn câu bằng chứng từ review thật, nên hệ thống giải thích được kiểu "Gợi ý vì bạn hay nhắc tới **độ bền**; người mua sản phẩm này nói: 'Very sturdy'", và không bịa nội dung.

Ba thành phần trên ứng với ba chủ đề của môn Khai phá web: Recommendation Systems (LightGCN), Opinion Mining (khai phá ý kiến theo khía cạnh dựa trên từ điển, Hu & Liu 2004) và Link Analysis (Personalized PageRank).

## 2.3. Giả thuyết

Nhóm đặt sáu giả thuyết trước khi chạy thực nghiệm. Bảng giữ đúng lời và dấu hiệu xác nhận đã đăng ký; tên cấu hình A–E, D′ theo mục 4.5. Kết quả kiểm tra: H1–H3, H5, H6 ở mục 5.3; H4 ở mục 5.4 và 5.5.

| ID | RQ | Giả thuyết | Dấu hiệu xác nhận |
| --- | --- | --- | --- |
| H1 | RQ1 | Mọi baseline lọc cộng tác đều kém hẳn ở nhóm thưa so với nhóm dày | NDCG nhóm thưa thấp hơn rõ NDCG nhóm dày ở cả ba baseline |
| H2 | RQ2 | PPR thuần (B) chỉ cải thiện ít so với LightGCN, vì cả hai cùng lan truyền trên đồ thị người dùng–sản phẩm | ΔNDCG của B so với A nhỏ, khoảng tin cậy có thể chứa 0 |
| H3 | RQ2, RQ3 | Nút khía cạnh (C) và điểm khớp khía cạnh (D) giúp nhóm thưa nhiều hơn nhóm dày | ΔNDCG nhóm thưa > ΔNDCG nhóm dày, hoặc ΔRecall@100 nhóm thưa > ΔRecall@100 nhóm dày |
| H4 | RQ2, RQ3 | Hệ thống E tốt nhất ở nhóm thưa và ngang LightGCN ở nhóm dày | ΔRecall@100 nhóm thưa (E − A) > 0, khoảng tin cậy 95% không chứa 0; ΔNDCG@10 nhóm thưa cùng dấu |
| H5 | RQ4 | Phương pháp từ điển có precision phát hiện khía cạnh cao hơn recall | P > R trên tập gold |
| H6 | RQ3 | Khớp sở thích cá nhân mang thêm thông tin ngoài chất lượng chung | D tốt hơn D′ ở nhóm thưa |

Với RQ5, giao thức thí nghiệm 2 ghi trước hai dự đoán: mức cải thiện của PPR trên LightCCF nhỏ hơn trên LightGCN, và khía cạnh không giúp ở cả hai mô hình nền. Giao thức này ghi ngày 15/12/2026, sau khi đã có kết quả test 1 của hai baseline năm 2025, nhưng trước khi ai trong nhóm chạy PPR hay khía cạnh trên LightCCF. Kết quả kiểm tra ở mục 5.8.6.
