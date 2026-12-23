# AspectRec — Gợi ý theo khía cạnh cho sản phẩm thưa tương tác

BTL Web Mining. Đề xuất: [`docs/DE_XUAT_BTL_AspectRec.md`](docs/DE_XUAT_BTL_AspectRec.md) · Kiểm tra dữ liệu: [`docs/BAO_CAO_KHA_THI_DU_LIEU.md`](docs/BAO_CAO_KHA_THI_DU_LIEU.md)

**Demo trực tuyến:** https://nhom7-web-mining.streamlit.app/ (Streamlit Community Cloud, chạy từ nhánh `demo-live`, tự cập nhật khi CI trên `main` xanh).

## Nhóm

Nguyễn Đình Tuấn Long (trưởng nhóm), Nguyễn Thị Nhã Linh, Nguyễn Minh Dương, Đào Mai Sơn, Nguyễn Lương Quỳnh Trang.

Quy trình làm việc trên GitHub (đặt tên nhánh, commit, pull request): [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Cấu trúc

Số "mục" trong chú thích là số mục của đề xuất.

```
aspectrec/            # gói Python dùng chung cho pipeline, demo và test
  aspects.py          #   taxonomy 11 khía cạnh, từ khóa, luật (mục 4.2–4.3), nguồn duy nhất
  opinion.py          #   Opinion Mining dựa trên từ điển (mục 4.3)
  profiles.py         #   w_u(a), s_i(a), Q(i), S_Aspect (mục 5)
  stageio.py          #   hồ sơ khía cạnh theo giai đoạn val / test (mục 3.3, 5)
  gold.py             #   đọc nhãn gold, P/R/F1, Cohen's kappa (mục 4.4)
  cfdata.py           #   dữ liệu cho lọc cộng tác: chỉ số, nhóm thưa/dày, đáp án (mục 3.3–3.5)
  cf.py               #   BPR-MF, LightGCN bằng PyTorch (mục 7.1); cần requirements-train.txt
  graph.py            #   đồ thị người dùng–sản phẩm–khía cạnh, PPR theo lô (mục 6)
  fusion.py           #   z-score, kết hợp điểm, top-K loại SP đã mua (mục 7.2)
  evaluate.py         #   chấm xếp hạng trên toàn bộ sản phẩm theo nhóm (mục 8.1–8.2)
  metrics.py          #   Recall/NDCG theo nhóm, thứ hạng, bootstrap (mục 8)
  pipeline.py         #   lưới A–E và D′, chọn tham số, bootstrap, xuất demo (mục 7–9)
  explain.py          #   lời giải thích theo mẫu (mục 9.1)
  schema.py           #   hợp đồng dữ liệu pipeline -> demo + kiểm tra (kể cả chống rò rỉ)
  fake.py             #   sinh artifact giả đúng schema
demo/app.py           # demo Streamlit (mục 9.2)

scripts/              # chạy theo thứ tự số
  01–06               #   chuẩn bị dữ liệu thật (Phụ lục A của đề xuất)
  07, 07b             #   Opinion Mining trên toàn bộ review train; phép thử bỏ từng khía cạnh
  08–10               #   lấy mẫu tập gold; chấm trên gold của nhóm; chấm trên Hu & Liu
  11, 11a, 12         #   baseline; xuất csv.gz; đóng gói build/aspectrec_colab.zip cho Colab/Kaggle
  13_explanations.py  #   tạo file chấm 30 lời giải thích, tính tỷ lệ đúng và kappa (mục 8.4)
  14_figures.py       #   vẽ Hình 1–3 từ results/
  15_make_test2.py    #   dựng tập test 2 (tháng 4/2023) cho thí nghiệm 2
  16_beta_theo_nhom.py  # β theo nhóm người dùng trên validation (R07)
  17_item_meta.py     #   lấy tên và ảnh sản phẩm cho demo từ metadata Amazon (T22)
  make_notebook.py    #   sinh các notebook (sửa ở đây, đừng sửa notebook bằng tay)
  check_huliu.py      #   kiểm tra nhanh bộ gold Hu & Liu và Opinion Lexicon
notebooks/
  aspectrec_pipeline.ipynb  # chạy toàn bộ phần gợi ý trên Kaggle/Colab (baseline -> PPR, gộp điểm -> test, demo)
  aspectrec_bo_sung.ipynb   # phân tích bổ sung trên test
  aspectrec_tn2_validation.ipynb  # thí nghiệm 2: 3 seed LightGCN, lưới β mở rộng, độ ổn định trên test 1
  aspectrec_tn2_test2.ipynb       # thí nghiệm 2: chạy test 2 một lần; chỉ được sinh sau khi giao thức đóng băng
tests/                # unit test + smoke test demo
tools/                # chạy test và demo trên máy có Windows Application Control

resources/            # Opinion Lexicon của Hu & Liu (2004); ánh xạ đặc trưng Hu & Liu -> khía cạnh
gold/                 # tập gold 100 review và file nhãn; g2/ là tập gold 60 review của thí nghiệm 2;
                      # giai_thich/ là file chấm lời giải thích
results/kaggle_2026-12-12/  # kết quả lần chạy Kaggle: Bảng 2, bootstrap, lưới validation, hình; bo_sung/, giai_thich/
artifacts/demo/       # kết quả thật thu gọn cho demo (300 người dùng test)

docs/                 # đề xuất (bản hiện hành và bản gốc), báo cáo kiểm tra dữ liệu
bao_cao/              # bản nháp sáu phần của báo cáo, hình chụp demo
.github/              # CI, CD, mẫu pull request và issue
.claude/, CLAUDE.md   # hướng dẫn cho Claude Code khi làm việc trong repo
```

## Chạy nhanh

```bash
pip install -r requirements-dev.txt
pytest                                    # 26 test, ~10 giây
streamlit run demo/app.py                 # chưa có artifacts/demo/ thì tự dùng dữ liệu giả
```

Các lệnh khác:

```bash
python -m aspectrec.fake artifacts/thu --seed 0     # ghi bộ dữ liệu giả ra đĩa
python -m aspectrec.schema artifacts/demo           # kiểm tra artifact trước khi commit
ASPECTREC_ARTIFACTS=artifacts/thu streamlit run demo/app.py
```

**Trên máy có Application Control (máy đã chạy kiểm tra dữ liệu):** DLL của pandas/pyarrow cài mới vào venv bị chặn, nên dùng Python có sẵn và chỉ lấy thêm các gói thuần Python từ `.venv`:

```bash
uv venv .venv && uv pip install --python .venv/Scripts/python.exe -r requirements-dev.txt
python -X utf8 tools/run_pytest.py -p no:cacheprovider   # test
python -X utf8 tools/run_streamlit.py                    # demo ở http://localhost:8765
```

## Chạy phần gợi ý trên Colab / Kaggle

Máy có Windows Application Control chặn torch và scipy, nên phần mô hình chạy trên Colab hoặc Kaggle:

1. Trên máy đã chia dữ liệu (đã chạy `scripts/07`):
   ```bash
   python scripts/12_prepare_colab.py data/w18_all_end0331      # -> build/aspectrec_colab.zip (~75 MB)
   ```
   Script chạy Opinion Mining cho review validation (giai đoạn test cần hồ sơ dựng trên train + val) và đóng gói mã nguồn, dữ liệu, hồ sơ khía cạnh của cả hai giai đoạn.
2. Colab: tải file zip lên `MyDrive/aspectrec/`. Kaggle: tạo Dataset từ file zip (Kaggle tự giải nén, notebook nhận được cả hai dạng), rồi *Add Input* Dataset đó vào notebook và chọn GPU T4 x2.
3. Mở `notebooks/aspectrec_pipeline.ipynb` trên Colab, chọn GPU T4, *Run all*.
4. Kết quả: `MyDrive/aspectrec/runs/REPORT.md` và `ket_qua_gui_lai.zip` (bảng validation, Bảng 2 trên test, bootstrap, thư mục `demo/` cho Streamlit, 30 lời giải thích để chấm).
5. Chép `runs/demo/` vào `artifacts/demo/` rồi commit: demo và CI sẽ dùng dữ liệu thật.

Notebook tự bỏ qua phần đã chạy xong, nên khi Colab ngắt kết nối chỉ cần *Run all* lại.

## Hợp đồng dữ liệu (pipeline → demo)

Demo **chỉ đọc** một thư mục artifact; không chạy mô hình (trừ tab Opinion Mining). Mỗi bảng là `<tên>.parquet` hoặc `<tên>.csv`, kèm `meta.json`. Định nghĩa đầy đủ ở `aspectrec/schema.py`:

| Bảng | Cột | Ai tạo |
| --- | --- | --- |
| `users` | user_id, n_train | TV1 |
| `items` | item_id, title, n_train, group (sparse/dense) | TV1 |
| `history` | user_id, item_id, timestamp, rating | TV1 |
| `review_aspects` | review_id, user_id, item_id, timestamp, aspect, polarity, score, evidence | TV2 |
| `user_profile` | user_id, aspect, w | TV2 |
| `item_profile` | item_id, aspect, n_pos, n_neg, n_neu, s | TV2 |
| `recs` | model, user_id, rank, item_id, score, c_lightgcn, c_ppr, c_aspect, c_quality | TV3, TV4 |
| `metrics` (tùy chọn) | model, group, metric, value, ci_low, ci_high, n_users | TV1 |
| `item_meta` (tùy chọn) | item_id, title, image_url, store; chỉ để hiển thị, sinh bằng `python scripts/17_item_meta.py artifacts/demo` | T22 |

`meta.json`: `{"is_fake": false, "train_end": "2023-01-21", "params": {"beta": …, "gamma": …, "lambda": …, "k": …}}`.

- `model` ∈ POP, BPR, A, B, C, D, D', E. Demo cần ít nhất A và E.
- `c_*` là đóng góp **đã nhân trọng số**, nên `score = Σ c_*`. Cột nào mô hình không dùng thì để trống.
- `schema.validate` kiểm tra: cột và kiểu; khía cạnh hợp lệ; nhóm khớp n_train; Σw = 1; s khớp công thức với k; **không review hay lịch sử nào từ `train_end` trở đi**; **không gợi ý sản phẩm đã mua trong train**; rank liên tục.

Xuất kết quả thật (ví dụ trên Colab), chỉ cho khoảng 200–500 người dùng demo để thư mục nhỏ:

```python
from aspectrec import schema
tables = {"users": users, "items": items, "history": history, "review_aspects": ra,
          "user_profile": up, "item_profile": ip, "recs": recs, "metrics": metrics_df}
meta = {"is_fake": False, "train_end": "2023-01-21", "params": {"beta": 0.3, "gamma": 0.5, "lambda": 0.3, "k": 3}}
assert schema.validate(tables, meta) == []
schema.save(tables, meta, "artifacts/demo", fmt="csv")   # hoặc fmt="parquet" nếu máy cho phép
```

## CI/CD

```
 push / PR ──► CI ─┬─ lint (ruff)
                   ├─ test (pytest, Ubuntu + Windows) ─ sinh dữ liệu giả + kiểm tra schema ─ kiểm tra artifacts/demo
                   └─ docker: build ảnh, chạy container, gọi /_stcore/health
 CI xanh trên main ──► CD ─┬─ đẩy ảnh lên ghcr.io/<owner>/<repo>-demo:{latest, sha}
                           └─ cập nhật nhánh demo-live ──► Streamlit Community Cloud tự deploy
```

| File | Kích hoạt | Việc |
| --- | --- | --- |
| `.github/workflows/ci.yml` | push lên main, mọi PR, bấm tay | Lint, test trên 2 hệ điều hành, build và chạy thử ảnh Docker |
| `.github/workflows/cd.yml` | CI thành công trên main, bấm tay | Đẩy ảnh Docker lên GHCR; đẩy commit đã qua CI sang nhánh `demo-live` |

Không cần secret nào: CD dùng `GITHUB_TOKEN` có sẵn.

**Thiết lập một lần:**

1. Tạo repo GitHub và đẩy mã lên nhánh `main` (`.gitignore` đã loại `data/`, khoảng 3 GB).
2. Settings → Actions → General → Workflow permissions: chọn **Read and write** (để CD đẩy nhánh `demo-live` và ảnh lên GHCR).
3. Settings → Branches: bảo vệ `main`, bắt buộc các check `lint`, `test (ubuntu-latest)`, `test (windows-latest)`, `docker` trước khi merge PR.
4. Streamlit Community Cloud (share.streamlit.io) → New app → chọn repo, nhánh **`demo-live`**, file `demo/app.py`, Python 3.11, không cần secret. Người deploy phải có quyền admin trên repo GitHub. Từ đó demo công khai chỉ cập nhật khi CI xanh. Đã deploy tại https://nhom7-web-mining.streamlit.app/.
5. Dự phòng khi thuyết trình không có mạng: `docker run -p 8501:8501 ghcr.io/<owner>/<repo>-demo:latest` rồi mở http://localhost:8501. Ảnh GHCR mặc định là private; đổi sang public trong trang Packages nếu cần.

## Nguồn

Opinion Lexicon: Minqing Hu và Bing Liu, "Mining and Summarizing Customer Reviews", KDD 2004 — https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html. Dữ liệu: Amazon Reviews 2023 (Hou và cộng sự, 2024).
