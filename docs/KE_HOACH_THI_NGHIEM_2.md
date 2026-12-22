# Kế hoạch thí nghiệm 2: cải tiến và kiểm chứng độc lập

Tài liệu này mô tả đợt thí nghiệm thứ hai của AspectRec: những việc cải tiến mô hình, Opinion Mining và lời giải thích mà nhóm làm sau khi đã có kết quả trên tập test. Ai làm việc nào thì xem bảng giao việc (gửi trong nhóm chat); tài liệu này chỉ mô tả việc, đầu vào, đầu ra và quy tắc.

## 1. Vì sao cần một tập test mới

Tập test hiện tại (27/2–31/3/2023) đã được dùng hai lần: một lần cho Bảng 2 và một lần cho phân tích bổ sung ở mục 5.5 của báo cáo. Ở phân tích bổ sung, nhóm thấy chọn β theo nhóm thưa (B\*, β = 1) cho Recall@100 nhóm thưa gần gấp 4 lần LightGCN. Nhưng B\* được chọn sau khi đã xem test, nên đây mới là một giả thuyết, chưa phải kết quả kiểm chứng.

Nếu nhóm tiếp tục sửa luật, chọn lại β hay thử β thích ứng rồi chấm trên chính tập test đó, con số sẽ đẹp lên nhưng không còn ý nghĩa. Vì vậy đợt này dùng một **tập test 2 chưa ai nhìn**: tháng 4/2023.

| | Test 1 (đã dùng) | **Test 2 (mới)** |
| --- | --- | --- |
| Khoảng thời gian | 27/2–31/3/2023 | 1/4–30/4/2023 |
| Người dùng được chấm | 11.650 | 3.206 |
| Lượt mua mới của người dùng đã có lịch sử | | 7.420 |
| Trong đó vào sản phẩm thưa (1–5 tương tác) | | 1.695 |
| Vào sản phẩm dày | | 3.578 |
| Vào sản phẩm chưa từng xuất hiện | | 2.147 (không chấm được, như test 1) |

Số liệu test 2 lấy từ `results/thi_nghiem_2/stats_test2.json`, do `scripts/15_make_test2.py` tính ngày 12/12/2026; "thưa" tính trên toàn bộ dữ liệu học đến 31/3. Bản đếm sơ bộ trước đó lệch một lượt mua.

Có một điểm yếu cần ghi trong báo cáo: từ tháng 4/2023 dữ liệu Amazon Reviews 2023 bị thu thập thiếu (tháng 4 chỉ có 134 nghìn tương tác, các tháng trước khoảng 190–230 nghìn; xem `docs/BAO_CAO_KHA_THI_DU_LIEU.md`). Test 2 nhỏ hơn test 1 khoảng 3,5 lần nên khoảng tin cậy sẽ rộng hơn. Test 2 dùng để **xác nhận hoặc bác bỏ** các kết luận, không dùng để so trực tiếp con số tuyệt đối với test 1.

## 2. Giao thức

1. **Chọn trên validation cũ.** Mọi tham số và mọi lựa chọn (β, chiến lược chọn β, β thích ứng, luật Opinion Mining v4, biến thể hồ sơ khía cạnh, bộ lọc lời giải thích) đều được chọn trên validation 21/1–27/2/2023, giống đợt 1.
2. **Đóng băng trước khi chạy test 2.** Trước khi chạy, nhóm ghi mọi lựa chọn vào `results/thi_nghiem_2/giao_thuc.md` và commit lên `main`. Mã commit đó được ghi vào báo cáo. Sau khi đã thấy kết quả test 2 thì không sửa gì nữa; mọi phân tích làm thêm phải ghi là "phân tích bổ sung".
3. **Chạy test 2 đúng một lần.** Học lại LightGCN và dựng lại hồ sơ khía cạnh, đồ thị trên toàn bộ dữ liệu đến 31/3/2023, rồi chấm trên tháng 4. Bootstrap theo người dùng, 1.000 lần, như đợt 1.
4. **Kết quả lưu ở thư mục mới** `results/thi_nghiem_2/`, không ghi đè `results/kaggle_2026-12-12/`.
5. **Người sửa luật không gán nhãn tập dùng để chấm luật đó.** Ví dụ người viết luật v4 không gán nhãn tập gold G2; người viết bộ lọc lời giải thích không chấm 60 lời giải thích mới.

Các cấu hình chạy trên test 2:

| Cấu hình | Vai trò |
| --- | --- |
| A: LightGCN | Mốc so sánh |
| B: LightGCN + PPR, β chọn theo NDCG@10 toàn bộ | Quy tắc chọn cũ |
| B-new: LightGCN + PPR, β chọn theo quy tắc mới (R02) | Ứng viên chính |
| E-new: như B-new, thêm khía cạnh (luật và hồ sơ tốt nhất trên validation) | Kiểm chứng vai trò của khía cạnh |
| B-adapt: β thích ứng theo độ thưa của người dùng (R07) | Nếu R07 xong kịp |
| PPR đứng riêng, Popularity | Tham chiếu |
| LightCCF, CAGED (R12) | Baseline năm 2025, tham số chọn trên validation |
| D-new, Q-new; LCCF-B, LCCF-D, LCCF-Q, LCCF-E (R13) | Thí nghiệm chéo backbone: hai nhánh LightGCN và LightCCF |

Các cặp so sánh đăng ký trước: B-new − A, E-new − B-new, B-new − B. Nếu có R07 thì thêm B-adapt − B-new. R12 thêm B-new − LightCCF và B-new − CAGED. R13 thêm các cặp trong và giữa hai nhánh (giao thức, mục 10).

## 3. Các việc

Mã việc bắt đầu bằng R để không trùng với các việc T của phần báo cáo và slide.

### R01. Dựng tập test 2 và notebook Kaggle

- **Làm gì:** viết script tạo tập test 2 theo đúng cách lọc của đợt 1 (khử trùng lặp, chỉ người dùng đã có lịch sử, bỏ cặp đã mua), xuất gói dữ liệu Kaggle mới, lấy mẫu tập gold G2, sinh notebook giai đoạn validation từ `scripts/make_notebook.py`, và viết khung `results/thi_nghiem_2/giao_thuc.md`.
- **Đầu ra:** `scripts/15_make_test2.py` kèm test, giai đoạn `test2` trong `aspectrec/cfdata.py`, `gold/g2/`, `notebooks/aspectrec_tn2_validation.ipynb` (3 seed LightGCN, lưới β mở rộng, chỉ số theo người dùng cho R07, độ ổn định trên test 1), file giao thức có chỗ trống.
- **Không thuộc R01:** notebook chạy test 2 được sinh ở R10, sau khi R04, R06, R07 đã chốt, vì nó phụ thuộc phiên bản luật, biến thể hồ sơ và cách chọn β.

### R02. Chiến lược chọn β

- **Hiện trạng:** lưới validation hiện có β ∈ {0,1; 0,3; 0,5; 1}. Với λ = 0, tăng β từ 0,1 lên 1 làm Recall@100 nhóm thưa tăng từ 0,0041 lên 0,0093, còn NDCG@10 nhóm dày giảm từ 0,0172 xuống 0,0151 (`results/kaggle_2026-12-12/fusion_val_all.csv`).
- **Làm gì:**
  1. So ba chiến lược trên validation: (a) chọn theo NDCG@10 toàn bộ, (b) chọn theo Recall@100 nhóm thưa, (c) chọn theo mục tiêu kết hợp J(β) = α · NDCG@10_dày / NDCG@10_dày(A) + (1 − α) · Recall@100_thưa / Recall@100_thưa(A). Hai thành phần được chia cho giá trị của A để cùng thang đo. **Chốt α = 0.5 ngay từ đầu**, ghi vào giao thức trước khi tính.
  2. Chiến lược (b) đang chọn β = 1, tức đúng mép lưới. Vì vậy cần mở rộng lưới β thêm {2; 4} trên validation; phần này chạy trên Kaggle.
  3. Vẽ hình β theo các chỉ số, có đánh dấu β mà mỗi chiến lược chọn.
- **Đầu ra:** bảng so sánh ba chiến lược, hình, và một quy tắc chọn β ghi vào giao thức.
- **Không làm:** không nhìn bảng test 1 để chọn α hay chọn chiến lược.

### R03. Độ ổn định theo seed

- **Thành phần nào ngẫu nhiên:** chỉ có phần học LightGCN (khởi tạo embedding và lấy mẫu âm). Opinion Mining, hồ sơ khía cạnh và PPR là tất định, nên đổi seed ở đó không có tác dụng. Bootstrap có seed riêng, đó là độ dao động khác.
- **Làm gì:** học LightGCN thêm 2 seed với đúng cấu hình đã chọn (tổng cộng 3 seed). Chấm A, B, B\*, E, E\* trên validation và test 1 với tham số đã chốt, không chọn lại. Tính trung bình ± độ lệch chuẩn cho NDCG@10, Recall@20, Recall@100, Recall@100 nhóm thưa, NDCG@10 nhóm dày; xem thứ hạng các cấu hình có đổi giữa các seed không. Ghi thời gian chạy và loại GPU của từng bước.
- **Đầu ra:** `results/thi_nghiem_2/on_dinh_seed/`, một bảng mean ± std, một đoạn cho mục 5.7 của báo cáo.
- **Ghi chú:** chấm lại test 1 ở đây được phép vì không chọn gì từ kết quả đó; vẫn phải ghi là phân tích độ ổn định.

### R04. Phân tích lỗi Opinion Mining và luật v4

- **Đầu vào:** `gold/loi_dev.csv`, ghi chú chấm lời giải thích trong `results/kaggle_2026-12-12/giai_thich/`, tập gold dev 30 review.
- **Làm gì:**
  1. Lập bảng phân loại lỗi, mỗi loại có ví dụ và số lần gặp theo từng khía cạnh. Các loại đã thấy: từ khóa đúng nhưng nghĩa khác ("fit nicely in your purse"), câu mô tả bị hiểu thành lời khen ("supports fast wireless charging"), tên phụ kiện bị nhận là khía cạnh ("screen saver"), khía cạnh ẩn không có từ khóa ("prongs are too short").
  2. Viết luật v4 cho các loại sửa được, mỗi luật có test trong `tests/test_opinion.py` (gồm cả câu "phản ví dụ" mà luật không được bắt nhầm). Tăng `LEXICON_VERSION`.
  3. Chấm v3 và v4 trên tập gold G2 (R05) **một lần**, báo F1 theo từng khía cạnh.
- **Không làm:** không sửa luật theo lỗi trên tập test 70 review cũ hay trên G2.
- **Đầu ra:** bảng phân loại lỗi, PR luật v4, bảng F1 theo khía cạnh v3 so với v4.

### R05. Gán nhãn tập gold G2

- **Làm gì:** hai người gán độc lập 60 review mới (lấy từ train, không trùng 100 review cũ), theo đúng `gold/HUONG_DAN_GAN_NHAN.md`. 30 review gán chung để tính kappa. Khoảng 45 phút mỗi người.
- **Đầu ra:** `gold/g2/nhan_A.xlsx`, `gold/g2/nhan_B.xlsx`.

### R06. Chất lượng hồ sơ khía cạnh người dùng

- **Đầu vào:** `user_aspect.csv.gz`, `item_aspect.csv.gz`, `review_aspects.csv.gz` trong gói dữ liệu Kaggle (giai đoạn val).
- **Làm gì:**
  1. Hồ sơ có khác nhau giữa người dùng không: phân bố số khía cạnh mỗi người, entropy của hồ sơ, độ giống trung bình giữa hai người bất kỳ so với độ giống với hồ sơ trung bình của cả tập.
  2. Tách **mức quan tâm** (người dùng nhắc khía cạnh đó bao nhiêu) với **chiều cảm xúc** (khen hay chê). Người hay chê pin vẫn là người quan tâm pin, nên điểm khớp có thể chỉ nên dùng mức quan tâm.
  3. Người dùng có ý kiến trái chiều về một khía cạnh, và người chỉ có 1 review nhắc khía cạnh đó: hồ sơ của họ tin được đến đâu; thử co hồ sơ về mức trung bình theo số review (shrinkage).
  4. S_Aspect trùng thông tin với PPR và độ phổ biến đến đâu: tương quan hạng giữa S_Aspect, điểm PPR và số tương tác của sản phẩm.
- **Đầu ra:** một báo cáo ngắn kèm hình, và tối đa 2 biến thể hồ sơ để R10 chấm trên validation (ví dụ: chỉ mức quan tâm; có shrinkage).
- **Vì sao không làm ablation C1/C2/C3:** hồ sơ người dùng đứng riêng không xếp hạng được sản phẩm, vì nó cần nhân với hồ sơ sản phẩm. Phần "chỉ khía cạnh sản phẩm" đã có là đối chứng D′, và "khía cạnh trong đồ thị" so với "khía cạnh trong điểm" đã có là C và D. Câu hỏi còn mở là khía cạnh có thêm thông tin gì ngoài PPR, và phần 4 ở trên trả lời câu đó.

### R07. β thích ứng theo độ thưa của người dùng

- **Làm gì:** chia người dùng theo số tương tác trong train (ví dụ 3 nhóm theo phân vị, ranh giới chốt trước), chọn β riêng cho từng nhóm trên validation. Bắt đầu chỉ với LightGCN + PPR; chỉ thêm khía cạnh nếu bước đầu có ích.
- **Đầu ra:** bảng β theo nhóm người dùng trên validation, quy tắc ghi vào giao thức.
- **Có thể cắt** nếu thiếu thời gian.

### R08. Bộ lọc lời giải thích và cập nhật demo

- **Làm gì:**
  1. Viết hàm kiểm tra một lời giải thích trước khi hiển thị: câu bằng chứng thuộc đúng sản phẩm được gợi ý, có từ khía cạnh với cảm xúc dương, không phải câu mô tả thuần, không phải nghĩa khác của từ khóa (danh sách cụm như "fits in my pocket" khi khía cạnh là Vừa vặn). Không đủ bằng chứng thì không tạo lời giải thích.
  2. Hạn chế dùng một câu bằng chứng cho nhiều người dùng: khi có nhiều câu hợp lệ, chọn câu gần với câu của chính người dùng đó.
  3. Phát triển và đo trên 30 mẫu đã chấm (`results/kaggle_2026-12-12/giai_thich/`): bộ lọc chặn được bao nhiêu mẫu sai và chặn nhầm bao nhiêu mẫu đúng.
  4. Thêm B-new và E-new vào phần so sánh mô hình trong demo.
- **Đầu ra:** PR sửa `aspectrec/explain.py` kèm test, PR sửa demo.

### R09. Chấm 60 lời giải thích mới

- **Làm gì:** sau R10, hai người (không phải người làm R08) chấm 60 lời giải thích từ test 2 theo `gold/giai_thich/HUONG_DAN_CHAM.md`. Mỗi người khoảng 40 phút.
- **Đầu ra:** tỷ lệ đúng và kappa, so với 71,7% của đợt 1.

### R10. Chạy kiểm chứng trên test 2 và chốt cấu hình

- **Làm gì:** chạy các biến thể của R04, R06, R07 trên validation để chọn, điền giao thức, commit, rồi chạy test 2 một lần trên Kaggle.
- **Đầu ra:** `results/thi_nghiem_2/`, bảng cấu hình cuối cùng (công thức điểm, tham số, cách chọn), bảng kết quả test 2 kèm bootstrap, mục mới 5.8 trong báo cáo.
- **Quy trình chạy (khung đã dựng sẵn):**
  1. Khi R02, R04, R06, R08 xong, điền hết ô `[CHƯA ĐIỀN]` trong `results/thi_nghiem_2/giao_thuc.md`.
  2. Chép `results/thi_nghiem_2/tham_so_chot.mau.json` thành `tham_so_chot.json`, điền tham số theo giao thức. Không dùng B-adapt thì xóa mục `B-adapt` và cặp `B-adapt − B-new`.
  3. Commit giao thức và file tham số. Đây là commit đóng băng.
  4. Chạy `python scripts/make_notebook.py`. Script chỉ sinh `notebooks/aspectrec_tn2_test2.ipynb` khi giao thức không còn ô trống và cả hai file đã commit; mã commit được nhúng vào notebook.
  5. Dựng lại gói dữ liệu bằng `scripts/12_prepare_colab.py` từ `main` mới nhất (đúng phiên bản luật đã chốt), tải lên Dataset bản mới, chạy notebook một lần.
  6. Điền mục 5.8.6 của `bao_cao/05_danh_gia.md`; tạo file chấm 60 lời giải thích cho R09 từ `cham_loi_giai_thich_test2.csv`.

### R11. So sánh với mô hình học sâu và LLM

- **Vì sao làm:** phương pháp từ điển đạt F1 phát hiện 0,65; lỗi chính là nghĩa khác của từ khóa và câu mô tả bị hiểu thành lời khen, đúng loại lỗi mà mô hình hiểu ngữ cảnh làm tốt hơn. Giảng viên nhiều khả năng sẽ hỏi "sao không dùng LLM", và nhóm cần trả lời bằng số đo được, không chỉ bằng lập luận.
- **Làm gì:** trên cùng tập gold (dev, test 70 review cũ, G2), so ba cách: từ điển (v3, v4); bản lai, trong đó từ điển tìm khía cạnh và câu bằng chứng còn một mô hình ABSA có sẵn trên Hugging Face gán cảm xúc; và LLM few-shot tự tìm cả khía cạnh lẫn cảm xúc. Prompt và cách ghép chỉ được chỉnh trên dev, sau đó chạy test cũ và G2 mỗi tập đúng một lần.
- **Đầu ra:** bảng F1 phát hiện, F1 bộ (khía cạnh, cảm xúc), macro-F1 cảm xúc; thời gian và chi phí ước tính nếu chạy trên 262 nghìn review; một đoạn cho Bảng 1 của báo cáo và câu trả lời Q&A.
- **Phạm vi:** đây là thí nghiệm so sánh, pipeline chính vẫn dùng từ điển. Chỉ khi bản lai tốt hơn rõ trên cả dev và G2 thì mới chạy nó trên toàn bộ review và thử một biến thể E trên validation trong R10. LLM không chạy trên toàn bộ dữ liệu.

### R12. Baseline năm 2025: LightCCF và CAGED

- **Vì sao làm:** baseline mạnh nhất hiện có là LightGCN (2020). Nhóm cài lại hai mô hình đã bình duyệt năm 2025 để trả lời câu hỏi "sao không so với mô hình mới hơn":
  - **LightCCF** (Zhang và cộng sự, SIGIR 2025): LightGCN cộng thêm loss tương phản gom láng giềng (NA), thiết kế cho dữ liệu rất thưa.
  - **CAGED** (Que và cộng sự, CIKM 2025): LightGCN có trọng số gom láng giềng do một VAE có điều kiện ước lượng, cập nhật đồ thị theo động lượng để giảm thiên lệch độ phổ biến.
- **Cách cài:** trong `aspectrec/cf.py`, dùng chung bộ chấm và cách lấy mẫu âm với LightGCN. Chỗ bài báo và code chính thức khác nhau thì theo code, trừ một điểm: code chính thức của CAGED cập nhật đồ thị khi Recall@20 trên **tập test** tăng. Ở đây điều kiện là NDCG@10 validation tăng (như bài báo); khi học lại với số epoch cố định thì phát lại đúng các epoch cập nhật đã ghi ở validation.
- **Điều chỉnh so với bài báo:** kích thước embedding 64 (như LightGCN của nhóm, CAGED gốc dùng 256), LightCCF dùng 3 lớp (bài gốc tốt nhất ở 3 lớp trên Amazon-book, bộ thưa nhất). Lưới ε của CAGED thêm 0,1 vì nhóm học khoảng 50 epoch thay vì 800–1.000 epoch như bài gốc, nên với ε nhỏ đồ thị gần như không đổi.
- **Làm gì:**
  1. Chạy `notebooks/aspectrec_r12_baseline_2025.ipynb` trên Kaggle (dùng Dataset hiện có, mã nguồn mới đã nhúng trong notebook). Notebook chọn tham số trên validation theo lưới và quy tắc ghi ở `results/thi_nghiem_2/giao_thuc.md`, mục 9, rồi chấm test 1 một lần (không chọn gì từ test 1).
  2. Lưu kết quả vào `results/thi_nghiem_2/r12_baseline_2025/`, điền mục 9 của giao thức và mục `baselines_2025` của `tham_so_chot.json`.
  3. R10 chấm hai mô hình trên test 2 cùng các cấu hình khác.
- **Đầu ra:** bảng validation của hai lưới, cấu hình chọn, bảng test 1, dòng LightCCF và CAGED trong bảng test 2.
- **Có thể cắt** nếu thiếu thời gian (sau R07).

### R13. Thí nghiệm chéo backbone: PPR và khía cạnh trên LightCCF

- **Vì sao làm:** ở R12, LightCCF vượt LightGCN và mọi cấu hình của hệ thống. Câu hỏi còn mở là PPR và khía cạnh có còn giúp khi gộp với một backbone mạnh hơn không (RQ5), hay mức cải thiện ở đợt 1 chỉ là bù cho thiên lệch độ phổ biến của LightGCN.
- **Thiết kế:** hai nhánh dùng cùng công thức gộp, cùng thành phần PPR và khía cạnh, cùng bộ chấm; chỉ khác điểm của backbone. Mỗi nhánh tự chọn tham số gộp trên validation theo cùng quy trình R02. Chi tiết đăng ký trước ở `results/thi_nghiem_2/giao_thuc.md`, mục 10.
- **Làm gì:**
  1. Chạy `notebooks/aspectrec_r13_cross_backbone.ipynb` trên Kaggle: mở rộng lưới LightCCF, chọn backbone, học 3 seed, chấm lưới gộp điểm của nhánh B trên validation.
  2. Lưu kết quả vào `results/thi_nghiem_2/r13_cross_backbone/`; điền mục 10 của giao thức.
  3. Khi R02 chốt quy trình chọn, áp cho cả hai nhánh để điền các cấu hình D-new, Q-new, LCCF-B, LCCF-D, LCCF-Q, LCCF-E trong `tham_so_chot.json`.
  4. R10 chấm cả hai nhánh trên test 2, kèm bootstrap hiệu của hai hiệu.
- **Đầu ra:** bảng lưới LightCCF mở rộng, đường β của hai nhánh trên validation, dòng của nhánh B trong bảng test 2, bảng hiệu của hai hiệu.
- **Phụ thuộc:** R12 (xong), R02 (để chọn tham số gộp).

## 4. Thứ tự phụ thuộc

```
R01 ───┬─> R02 ──┐
       ├─> R03   │
       └─> R07 ──┤
R05 ─> R04, R11 ─┼─> R10 (đóng băng, chạy test 2) ─> R09
R06 ─────────────┤
R08 ─────────────┤
R12 ─> R13 ──────┘
```

R02, R04, R06, R08, R11 bắt đầu được ngay. Riêng phần chấm G2 của R04 và R11 phải đợi R05 xong.

## 5. Lấy dữ liệu

- Thư mục `data/` không có trong repo. Trưởng nhóm chia sẻ Dataset Kaggle `aspectrec_colab` (riêng tư) cho từng thành viên; mỗi người dùng tài khoản Kaggle của mình.
- R06 chạy được bằng pandas trên máy cá nhân hoặc notebook Kaggle CPU.
- R02 (phần lưới mở rộng), R03, R07 dùng chung một lần chạy `notebooks/aspectrec_tn2_validation.ipynb` trên GPU Kaggle (Long chạy rồi chia kết quả). R10 cần thêm một notebook chạy test 2. Notebook sinh từ `scripts/make_notebook.py`, không sửa file `.ipynb` trực tiếp.
- File gán nhãn G2 và file chấm lời giải thích được tạo sẵn và để trong repo, người gán nhãn không cần dữ liệu gốc.

## 6. Nếu thiếu thời gian

Cắt theo thứ tự: R07, rồi R12, rồi R09, rồi phần LLM của R11 (giữ bản lai), rồi phần co hồ sơ về trung bình (shrinkage) của R06. Không cắt R01, R02, R10: thiếu ba việc này thì không có kết quả kiểm chứng nào.
