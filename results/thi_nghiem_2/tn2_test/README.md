# Thí nghiệm 2: test 2 (R10)

Chạy ngày 22/12/2026 lúc 04:17 (UTC) trên Kaggle (Tesla T4, 17 phút) bằng `notebooks/aspectrec_tn2_test2.ipynb`. Giao thức đóng băng ở commit `ae152fe2d67ceb2a78a5c4306fc5a7bf429deaae`. Gói dữ liệu tạo lúc 2026-12-22T03:07:15, luật v3. Tham số trong `tham_so_da_dong_bang.json` trùng hoàn toàn với `results/thi_nghiem_2/tham_so_chot.json`.

Test 2 là tháng 4/2023: 3.206 người dùng được chấm. 1.231 người trong số đó mua sản phẩm thưa, tổng cộng 1.695 lượt; 1.998 người mua sản phẩm dày, tổng cộng 3.578 lượt.

## Lần chạy hỏng trước đó

Lần chạy đầu tiên cùng ngày dừng ở ô kiểm tra gói dữ liệu với lỗi `Gói dữ liệu chứa mã nguồn cũ (chưa có β thích ứng)`. Nguyên nhân là Kaggle còn giữ gói cũ ngày 12/12 trong Dataset và notebook đọc phải gói đó. Notebook dừng trước khi đọc dữ liệu test 2 và trước khi học mô hình nào, nên không có số nào của test 2 được in ra. Nhóm tải lại gói đúng tên rồi chạy lại. Lần chạy lưu ở đây là lần chạy test 2 duy nhất có kết quả.

## Kết luận

So với các kết luận của đợt 1 (mục 5.2–5.5 báo cáo) và các dự đoán ghi trước trong giao thức (mục 10):

| Kết luận | Test 2 | Bằng chứng (`bootstrap_test2.csv`) |
| --- | --- | --- |
| PPR cải thiện NDCG@10 toàn bộ so với LightGCN | **Xác nhận** | B-new − A: +0,0015, khoảng [0,0006; 0,0024]; Recall@100 +0,0052, khoảng [0,0029; 0,0082] |
| PPR cải thiện Recall@100 nhóm thưa | **Chưa đủ bằng chứng** | B-new − A: +0,0008, khoảng [0,0000; 0,0024] |
| Tín hiệu khía cạnh không giúp thêm | **Xác nhận, và còn làm kém đi** | E-new − B-new: NDCG@10 −0,0011, khoảng [−0,0018; −0,0005]; Recall@100 −0,0041, khoảng [−0,0067; −0,0019] |
| S_Aspect hơn Q(i) ở Recall@100 toàn bộ | **Không lặp lại** | D-new − Q-new: +0,0008, khoảng [−0,0008; 0,0028] |
| B\* hơn A ở nhóm thưa (mục 5.5, phân tích bổ sung) | **Không lặp lại** | B\* − A, Recall@100 thưa: −0,0005, khoảng [−0,0032; 0,0022] |
| B\* hơn A ở NDCG@10 toàn bộ | **Xác nhận** | B\* − A: +0,0015, khoảng [0,0004; 0,0026] |
| B\* khác B-new | Không khác | mọi chỉ số đều có khoảng chứa 0 |
| β theo nhóm người dùng (B-adapt) giúp thêm | **Không** | B-adapt − B-new: Recall@100 −0,0018, khoảng [−0,0032; −0,0005]; NDCG@10 không khác |
| LightCCF mạnh hơn hệ thống | **Xác nhận** | B-new − LightCCF: Recall@20 −0,0050, Recall@100 −0,0099, đều có ý nghĩa; NDCG@10 −0,0010, khoảng [−0,0027; 0,0006] |
| CAGED không hơn LightGCN | **Xác nhận** | B-new − CAGED: NDCG@10 +0,0014, khoảng [0,0006; 0,0024]; CAGED gần trùng A ở mọi chỉ số |
| PPR vẫn giúp trên LightCCF | **Có, nhưng ít hơn** | LCCF-B − LightCCF: NDCG@10 +0,0005, khoảng [0,0002; 0,0010]; Recall@100 không có ý nghĩa |
| Dự đoán R13: mức cải thiện của PPR trên LightCCF nhỏ hơn trên LightGCN | **Xác nhận** | hiệu của hai hiệu: NDCG@10 −0,0010, khoảng [−0,0018; −0,0001]; Recall@100 −0,0039, khoảng [−0,0070; −0,0010] (`bootstrap_hieu_hai_hieu_test2.csv`) |
| Dự đoán R13: khía cạnh không giúp ở cả hai nhánh | **Xác nhận** | LCCF-E − LCCF-B không có ý nghĩa ở mọi chỉ số; E-new − B-new âm có ý nghĩa |

Cấu hình có NDCG@10 toàn bộ cao nhất là LCCF-B (0,0093), sau đó là LCCF-E (0,0091) và LightCCF (0,0087). Trong nhánh LightGCN, B-new và B\* cao nhất (cùng 0,0077), so với 0,0063 của A.

## Đọc kết quả nhóm thưa thế nào

Nhóm thưa gần như không kiểm định được trên test 2. Mọi cấu hình chỉ trúng 0–2 lượt trong top-10 trên 1.695 lượt mua sản phẩm thưa, và nhiều khoảng tin cậy có cận dưới đúng bằng 0. Theo mục 10 của giao thức, những trường hợp này ghi là "chưa đủ bằng chứng", không kết luận là "không khác nhau". Các chỉ số nhóm thưa dưới đây chỉ để mô tả:

- PPR đứng riêng có Recall@100 thưa 0,0052, cao nhất nhánh LightGCN (A: 0,0032), nhưng thứ hạng trung vị của sản phẩm thưa đúng kém hơn hẳn (11.981 so với 7.977).
- B\* có Recall@100 thưa 0,0027, thấp hơn A. Ở test 1 con số này là 0,0064 so với 0,0017.
- Nhánh LightCCF có Recall@100 thưa từ 0,0056 đến 0,0068, cao hơn mọi cấu hình của nhánh LightGCN.

## Những điều cần lưu ý

- **Test 2 nhỏ hơn test 1 gần 4 lần** (3.206 so với 11.650 người dùng), nên khoảng tin cậy rộng hơn.
- **Không hiệu chỉnh cho nhiều phép so sánh.** Có 12 cặp, mỗi cặp 9 chỉ số theo nhóm, cộng 12 dòng hiệu của hai hiệu. Các kết luận "xác nhận" ở trên đều dựa trên các chỉ số chính NDCG@10 và Recall@100 nhóm toàn bộ đã ghi trong giao thức.
- **Mức trùng top-20 với Popularity** (`trung_top20_pop.json`): LightGCN 16%, PPR λ = 0 8%, PPR λ = 0,1 22%. Thứ tự giống đợt 1: nút khía cạnh kéo PPR về phía sản phẩm phổ biến.

## File

- `REPORT_TN2_TEST.md`: báo cáo notebook in ra.
- `tham_so_da_dong_bang.json`: tham số và mã commit notebook đã nhúng.
- `bang_test2.csv`: bảng đầy đủ mọi cấu hình, mọi nhóm.
- `bootstrap_test2.csv`: bootstrap 1.000 lần cho 12 cặp đăng ký trước.
- `bootstrap_hieu_hai_hieu_test2.csv`: hiệu của hai hiệu giữa hai backbone (R13).
- `per_user_test2.csv.gz`: chỉ số theo người dùng của mọi cấu hình gộp.
- `cham_loi_giai_thich_test2.csv`: 60 lời giải thích của E-new để hai người chấm (R09); các cột chấm còn trống.
- `trung_top20_pop.json`: mức trùng top-20 với Popularity.
- `run_lgcn_test2.json`, `lgcn_test2_*`, `lightccf_test2_*`, `caged_test2_*`, `pop_test2_*`: cấu hình, đường học, chỉ số theo nhóm và theo người dùng của từng mô hình nền.
- `manifest_goi_du_lieu.json`: thông tin gói dữ liệu Kaggle.

Không lưu embedding (khoảng 33 MB mỗi mô hình).
