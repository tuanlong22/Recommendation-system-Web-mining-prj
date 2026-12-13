"""Sinh notebooks/aspectrec_pipeline.ipynb từ mã nguồn này (sửa ở đây rồi chạy lại, đừng sửa notebook bằng tay)."""
import json
from pathlib import Path

import pandas as pd


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": s.strip("\n").splitlines(keepends=True)}

cells = [
md("""
# AspectRec: chạy toàn bộ phần gợi ý trên Colab / Kaggle

Notebook này làm hết phần còn lại của đề tài, theo đúng đề xuất:

| Phần | Việc | Mục đề xuất |
| --- | --- | --- |
| 1 | Baseline Popularity, BPR-MF, LightGCN trên validation, chọn cấu hình tốt nhất | 7.1 |
| 2 | PPR trên đồ thị dị thể; lưới 137 tổ hợp cho A, B, C, D, D′, E trên validation; chọn β, γ, λ, k | 6, 7.2, 7.3 |
| 3 | Học lại trên train + val, chạy test **một lần**, bootstrap, xuất dữ liệu demo và 30 lời giải thích để chấm | 3.3, 8, 9 |

**Bạn chỉ cần:**
1. **Colab:** tải `aspectrec_colab.zip` lên Google Drive, vào thư mục `MyDrive/aspectrec/`.\n   **Kaggle:** *Create → New Dataset*, kéo file zip vào (Kaggle tự giải nén, không sao), *Create*. Trong notebook bấm *Add Input* ở cột phải và chọn Dataset đó.
2. *Runtime → Change runtime type → **T4 GPU*** (Kaggle: *Settings → Accelerator → **GPU T4 x2***; Kaggle cũng không cần bật Internet).
3. **Colab:** *Runtime → Run all*. Lần đầu Colab hỏi quyền truy cập Drive, bấm đồng ý. Kết quả ghi thẳng lên Drive nên không mất khi Colab ngắt.\n   **Kaggle: đừng bấm Run all.** Bấm **Save Version** (góc trên bên phải) → chọn **Save & Run All (Commit)** → **Save**. Kaggle chạy nền trên máy chủ, bạn tắt máy hay đóng trình duyệt cũng không sao (giới hạn 12 giờ, notebook cần khoảng 70 phút). Kết quả được lưu vĩnh viễn trong phiên bản đó.
4. **Lấy kết quả.** Colab: file `ket_qua_gui_lai.zip` và `REPORT.md` trong `MyDrive/aspectrec/runs/`. Kaggle: mở lại notebook (trang xem, không phải trang sửa) → tab **Output** → tải `ket_qua_gui_lai.zip` và `REPORT.md` ở ngay đầu danh sách. Gửi lại cả hai file (REPORT.md chính là nội dung in ra ở ô cuối).

**Nếu Colab ngắt kết nối:** bấm *Run all* lại. Những gì đã xong được lưu trên Drive và tự bỏ qua. (Trên Kaggle, phiên chạy nền không bị ngắt; nếu nó báo lỗi, mở tab *Logs* của phiên bản đó và gửi lại đoạn cuối.)
**Nếu một ô báo lỗi:** copy thông báo lỗi gửi lại, đừng sửa code.
"""),
code("""
# ===== Ô cấu hình: thường không cần sửa =====
ZIP_NAME = "aspectrec_colab.zip"
DRIVE_DIR = "/content/drive/MyDrive/aspectrec"   # Colab: thư mục chứa file zip; kết quả ghi vào DRIVE_DIR/runs
N_DEMO_USERS = 300                               # số người dùng xuất cho demo
"""),
code("""
# ===== Chuẩn bị: tìm gói dữ liệu, chép vào thư mục làm việc, kiểm tra GPU =====
import glob, gzip, json, os, shutil, subprocess, sys, time, zipfile
T_START = time.time()
KAGGLE_IN, KAGGLE_OUT = "/kaggle/input", "/kaggle/working"
ON_KAGGLE = os.path.exists(KAGGLE_OUT)
NEED = ["code/aspectrec/pipeline.py", "code/scripts/11_train_cf.py",
        "data/interactions_train.csv.gz", "data/interactions_val.csv.gz", "data/interactions_test.csv.gz",
        "data/stage_val/user_aspect.csv.gz", "data/stage_val/item_aspect.csv.gz",
        "data/stage_test/user_aspect.csv.gz", "data/stage_test/item_aspect.csv.gz",
        "data/stage_test/review_aspects.csv.gz"]

def show_tree(root, depth=4):
    for d, dirs, files in os.walk(root):
        level = d[len(root):].count(os.sep)
        if level >= depth:
            dirs[:] = []
            continue
        print("  " * level + (os.path.basename(d) or d) + "/  " + ", ".join(sorted(files)[:6]))

if ON_KAGGLE:
    # Kaggle thường tự giải nén file zip khi tạo Dataset: nhận cả file zip lẫn thư mục đã giải nén
    RUNS, WORK = f"{KAGGLE_OUT}/runs", "/tmp/aspectrec"  # chỉ runs/ nằm trong Output được Kaggle lưu lại
    zips = glob.glob(f"{KAGGLE_IN}/**/{ZIP_NAME}", recursive=True)
    dirs = [os.path.dirname(m) for m in glob.glob(f"{KAGGLE_IN}/**/manifest.json", recursive=True)
            if os.path.isdir(os.path.join(os.path.dirname(m), "code"))]
    if not zips and not dirs:
        print(f"Nội dung {KAGGLE_IN}:")
        show_tree(KAGGLE_IN)
        raise FileNotFoundError("Không thấy gói dữ liệu. Bấm 'Add Input' (cột phải) và thêm Dataset chứa "
                                f"{ZIP_NAME}, rồi chạy lại. Nếu đã thêm mà vẫn lỗi, gửi lại phần in ở trên.")
    SRC = zips[0] if zips else dirs[0]
else:
    from google.colab import drive
    drive.mount("/content/drive")
    RUNS, WORK, SRC = f"{DRIVE_DIR}/runs", "/content/aspectrec", f"{DRIVE_DIR}/{ZIP_NAME}"
    assert os.path.exists(SRC), f"Không thấy {SRC}: tải file zip lên đúng chỗ rồi chạy lại"
print("Gói dữ liệu đọc từ:", SRC)

if SRC.endswith(".zip"):
    with zipfile.ZipFile(SRC) as z:
        manifest = json.loads(z.read("manifest.json"))
else:
    manifest = json.load(open(f"{SRC}/manifest.json", encoding="utf-8"))
READY = f"{WORK}/.ready.json"
if not os.path.exists(READY) or json.load(open(READY, encoding="utf-8")) != manifest:
    shutil.rmtree(WORK, ignore_errors=True)
    if SRC.endswith(".zip"):
        with zipfile.ZipFile(SRC) as z:
            z.extractall(WORK)
    else:
        shutil.copytree(SRC, WORK)
    # Nếu Kaggle đã giải nén cả file .csv.gz thành .csv thì nén lại, để mã nguồn đọc đúng tên file
    for f in glob.glob(f"{WORK}/data/**/*.csv", recursive=True):
        if not os.path.exists(f + ".gz"):
            with open(f, "rb") as src_f, gzip.open(f + ".gz", "wb", compresslevel=1) as dst_f:
                shutil.copyfileobj(src_f, dst_f)
    missing = [x for x in NEED if not os.path.exists(f"{WORK}/{x}")]
    if missing:
        show_tree(WORK)
        raise FileNotFoundError(f"Gói dữ liệu thiếu {missing}: gửi lại phần in ở trên")
    json.dump(manifest, open(READY, "w", encoding="utf-8"))
CODE, DATA = f"{WORK}/code", f"{WORK}/data"
os.makedirs(RUNS, exist_ok=True)
os.chdir(CODE)
sys.path.insert(0, CODE)
prev = f"{RUNS}/manifest.json"
if os.path.exists(prev) and json.load(open(prev, encoding="utf-8"))["created"] != manifest["created"]:
    print("CHÚ Ý: thư mục runs/ chứa kết quả của một gói zip KHÁC. Nếu dữ liệu đã đổi, xóa runs/ rồi chạy lại.")
json.dump(manifest, open(prev, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

def sh(cmd):
    # Chạy lệnh, in kết quả trực tiếp, dừng notebook nếu lỗi
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env=env)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"Lệnh lỗi (mã {p.returncode}): {cmd}")

import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
if GPU:
    try:
        torch.ones(8, device="cuda").sum().item()
    except Exception as e:
        raise RuntimeError(f"GPU {GPU} không chạy được với torch {torch.__version__} ({e}). "
                           "Trên Kaggle chọn Accelerator 'GPU T4 x2' rồi chạy lại.") from e
print("Gói dữ liệu:", manifest["created"], "| luật", manifest["lexicon_version"])
print("torch", torch.__version__, "| GPU:", GPU or "KHÔNG CÓ (sẽ rất chậm: đổi runtime sang GPU)")
print("Kết quả lưu ở:", RUNS)
"""),
md("""
### Kiểm tra nhanh mã nguồn trên máy này

Chạy các test của phần mô hình, đồ thị và pipeline (khoảng 1 phút). Nếu ô này lỗi, gửi lại thông báo lỗi.
"""),
code("""
import importlib.util
if importlib.util.find_spec("pytest") is None:  # Colab và Kaggle thường có sẵn
    subprocess.run("pip -q install pytest", shell=True)
    importlib.invalidate_caches()
if importlib.util.find_spec("pytest") is None:
    print("Không cài được pytest (Kaggle chưa bật Internet?): bỏ qua bước kiểm tra nhanh, chạy tiếp.")
else:
    sh("python -m pytest -q -p no:cacheprovider tests/test_cf_torch.py tests/test_graph.py tests/test_cf_eval.py tests/test_pipeline.py")
"""),
md("""
## Phần 1. Baseline trên validation (mục 7.1)

Popularity phải ra đúng NDCG@10 = 0.0040 (đã đo trên máy). Sau đó chạy 4 cấu hình BPR-MF và 4 cấu hình LightGCN; mỗi cấu hình dừng sớm theo NDCG@10 trên validation.
"""),
code("""
import pandas as pd
pd.set_option("display.width", 200)

def run11(name, args, stage="val"):
    out = f"{RUNS}/{name}"
    if os.path.exists(f"{out}/summary.csv"):
        print("Đã có, bỏ qua:", name)
        return out
    print("=" * 25, name, "=" * 25)
    sh(f'python scripts/11_train_cf.py "{DATA}" --stage {stage} {args} --out "{out}"')
    return out

pop = run11("pop_val", "--model pop")
v = pd.read_csv(f"{pop}/summary.csv").set_index("group").loc["all", "ndcg@10"]
assert abs(v - 0.0040) < 5e-4, f"Popularity NDCG@10 = {v:.4f}, khác 0.0040: dữ liệu không đúng bản đã chia"
print(f"Popularity khớp: NDCG@10 = {v:.4f}")
"""),
code("""
GRID = [
    ("bpr_lr1e-3_reg1e-4", "--model bpr --lr 1e-3 --reg 1e-4"),
    ("bpr_lr1e-3_reg1e-5", "--model bpr --lr 1e-3 --reg 1e-5"),
    ("bpr_lr5e-3_reg1e-4", "--model bpr --lr 5e-3 --reg 1e-4"),
    ("bpr_lr5e-3_reg1e-5", "--model bpr --lr 5e-3 --reg 1e-5"),
    ("lgcn2_lr1e-3_reg1e-4", "--model lightgcn --layers 2 --lr 1e-3 --reg 1e-4"),
    ("lgcn3_lr1e-3_reg1e-4", "--model lightgcn --layers 3 --lr 1e-3 --reg 1e-4"),
    ("lgcn2_lr1e-3_reg1e-5", "--model lightgcn --layers 2 --lr 1e-3 --reg 1e-5"),
    ("lgcn3_lr1e-3_reg1e-5", "--model lightgcn --layers 3 --lr 1e-3 --reg 1e-5"),
]
T1 = time.time()
for name, args in GRID:
    run11(f"{name}_val", args)
print(f"Phần 1 xong sau {(time.time() - T1) / 60:.0f} phút")
"""),
code("""
def run_rows(pattern):
    rows = []
    for f in sorted(glob.glob(f"{RUNS}/{pattern}/run.json")):
        r = json.load(open(f, encoding="utf-8"))
        s = {d["group"]: d for d in r["summary"]}
        rows.append({"run": os.path.basename(os.path.dirname(f)), "model": r["model"],
                     "best_epoch": r.get("best_epoch"), "ndcg@10": s["all"]["ndcg@10"],
                     "recall@20": s["all"]["recall@20"], "recall@100": s["all"]["recall@100"],
                     "ndcg@10 thưa": s["sparse"]["ndcg@10"], "recall@100 thưa": s["sparse"]["recall@100"],
                     "rank tv thưa": s["sparse"]["median_best_rank"], "hits@10 thưa": s["sparse"]["hits@10"],
                     "ndcg@10 dày": s["dense"]["ndcg@10"], "phút": round(r["seconds"] / 60, 1),
                     "config": r.get("config")})
    return pd.DataFrame(rows)

base = run_rows("*_val")
base.drop(columns="config").to_csv(f"{RUNS}/baseline_val.csv", index=False)
display(base.drop(columns="config").round(4))
chosen = {}
for m in ("bpr", "lightgcn"):
    r = base[base.model == m].sort_values("ndcg@10", ascending=False).iloc[0]
    chosen[m] = {"run": r["run"], "best_epoch": int(r["best_epoch"]), "config": r["config"]}
json.dump(chosen, open(f"{RUNS}/chosen_baselines.json", "w"), indent=2)
print("Chọn:", {m: (c["run"], c["best_epoch"]) for m, c in chosen.items()})
"""),
md("""
## Phần 2. PPR và gộp điểm trên validation (mục 6, 7.2, 7.3)

Dựng 4 đồ thị (λ = 0; 0.1; 0.3; 0.5), tính PPR theo lô, rồi chấm 137 tổ hợp: A, B (β), C (β, λ), D và D′ (γ, k), E (β, γ, λ, k) và từng thành phần đứng riêng. Mỗi cấu hình lấy tổ hợp có NDCG@10 toàn bộ cao nhất; tổ hợp tốt nhất theo nhóm thưa cũng được ghi lại.
"""),
code("""
import numpy as np
from aspectrec import cfdata, stageio
from aspectrec import evaluate as E
from aspectrec import pipeline as P

T2 = time.time()
data_val = cfdata.load(DATA, "val")
asp_val = stageio.load(f"{DATA}/stage_val", data_val)
emb_val = P.load_embeddings(f"{RUNS}/{chosen['lightgcn']['run']}", data_val)
comps_val = P.components(data_val, emb_val, asp_val)
print("PPR chạy bằng:", comps_val["ppr_l0"].backend)
table = P.combo_table()
f_res = f"{RUNS}/fusion_val_all.csv"
if os.path.exists(f_res):
    res_val = pd.read_csv(f_res)
    print("Đã có, bỏ qua lưới:", f_res)
else:
    res_val, _ = P.run_grid(data_val, comps_val, table, log=print)
    res_val.to_csv(f_res, index=False)
best_all, best_sparse = P.select(res_val, "ndcg@10 all"), P.select(res_val, "ndcg@10 sparse")
params = P.params_of(best_all)
params_test = {c: params[c] for c in P.CONFIGS}
params_test["E@sparse"] = P.params_of(best_sparse)["E"]
json.dump({"best_all": params, "best_sparse": P.params_of(best_sparse)}, open(f"{RUNS}/params_val.json", "w"), indent=2)
COLS = ["combo", "ndcg@10 all", "recall@20 all", "ndcg@10 sparse", "recall@100 sparse", "median_best_rank sparse",
        "hits@10 sparse", "ndcg@10 dense"]
print("Tốt nhất theo NDCG@10 toàn bộ:")
display(best_all[COLS].round(4))
print("Tốt nhất theo NDCG@10 nhóm thưa:")
display(best_sparse[COLS].round(4))

rng = np.random.default_rng(0)
us = rng.choice(data_val.eval_users, size=min(2000, len(data_val.eval_users)), replace=False)
popf = E.popularity_scores(data_val)
overlap = {"LightGCN": P.topk_overlap(comps_val["lgcn"], popf, data_val, us)}
for lam in sorted({0.0, params["C"]["lam"], params["E"]["lam"]}):
    overlap[f"PPR λ={lam:g}"] = P.topk_overlap(comps_val[P.ppr_key(lam)], popf, data_val, us)
json.dump(overlap, open(f"{RUNS}/overlap_pop_top20.json", "w"), indent=2, ensure_ascii=False)
print("Trùng top-20 với Popularity (mục 6.2):", {k: round(v, 3) for k, v in overlap.items()})
print(f"Phần 2 xong sau {(time.time() - T2) / 60:.0f} phút")
"""),
md("""
## Phần 3. Test (chỉ một lần), bootstrap, xuất demo (mục 3.3, 8, 9)

Học lại LightGCN và BPR-MF trên train + val với số epoch đã chọn, dựng lại đồ thị và hồ sơ trên train + val, rồi chấm mọi cấu hình bằng đúng tham số đã chọn ở Phần 2. **Không chỉnh tham số theo kết quả test.**
"""),
code("""
T3 = time.time()
def cli(c, epochs):
    return (f"--model {c['model']} --dim {c['dim']} --layers {c['layers']} --lr {c['lr']} --reg {c['reg']} "
            f"--batch {c['batch']} --seed {c['seed']} --epochs {epochs} --no-early-stop")

lg_te = run11("lightgcn_test", cli(chosen["lightgcn"]["config"], chosen["lightgcn"]["best_epoch"]), stage="test")
bpr_te = run11("bpr_test", cli(chosen["bpr"]["config"], chosen["bpr"]["best_epoch"]), stage="test")
pop_te = run11("pop_test", "--model pop", stage="test")

data_te = cfdata.load(DATA, "test")
asp_te = stageio.load(f"{DATA}/stage_test", data_te)
lams = sorted({0.0} | {p["lam"] for p in params_test.values() if p.get("lam") is not None})
ks = sorted({p["k"] for p in params_test.values() if p.get("k") is not None})
comps_te = P.components(data_te, P.load_embeddings(lg_te, data_te), asp_te, lams=tuple(lams), ks=tuple(ks))
tab_te = P.table_from_params(params_test)
res_te, pu_te = P.run_grid(data_te, comps_te, tab_te, log=print)
pd.concat([d.assign(combo=c) for c, d in pu_te.items()]).to_csv(f"{RUNS}/per_user_test.csv.gz", index=False)
pu_pop = pd.read_csv(f"{pop_te}/per_user.csv.gz")
pu_bpr = pd.read_csv(f"{bpr_te}/per_user.csv.gz")
ref = []
for name, d in (("POP", pop_te), ("BPR", bpr_te)):
    s = pd.read_csv(f"{d}/summary.csv")
    ref.append({"combo": name, "config": name, **P._wide(s)})
table2 = pd.concat([pd.DataFrame(ref), res_te], ignore_index=True)
table2.to_csv(f"{RUNS}/bang2_test.csv", index=False)
per_model = {**{c: pu_te[c] for c in tab_te.combo}, "POP": pu_pop, "BPR": pu_bpr}
boot = P.bootstrap(per_model)
boot.to_csv(f"{RUNS}/bootstrap_test.csv", index=False)
display(table2[["combo"] + COLS[1:]].round(4))
display(boot.round(4))
print(f"Phần 3 (test) xong sau {(time.time() - T3) / 60:.0f} phút")
"""),
code("""
# Xuất dữ liệu cho demo Streamlit + 30 lời giải thích để chấm (mục 8.4, 9)
users_demo = P.demo_users(data_te, N_DEMO_USERS)
Ub, Ib = P.load_embeddings(bpr_te, data_te)
raw = {"POP": E.popularity_scores(data_te), "BPR": lambda ub: Ub[ub] @ Ib.T}
weights = {c: w for c, w in zip(tab_te.combo, tab_te.weights, strict=True) if c in P.CONFIGS}
recs = P.demo_recs(data_te, comps_te, weights, users_demo, raw=raw)
met = P.metrics_long({**{c: pu_te[c] for c in P.CONFIGS}, "POP": pu_pop, "BPR": pu_bpr})
learn_te = pd.concat([cfdata.read_split(DATA, "train"), cfdata.read_split(DATA, "val")], ignore_index=True)
errs = P.export_demo(f"{RUNS}/demo", data_te, f"{DATA}/stage_test", learn_te, recs, met, params_test,
                     k=params_test["E"]["k"])
print("Demo hợp lệ theo schema" if not errs else f"LỖI schema demo: {errs}")
ex = P.explanation_sample(f"{RUNS}/cham_loi_giai_thich.csv", recs, f"{DATA}/stage_test")
print(f"Đã lấy {len(ex)} lời giải thích để chấm: {RUNS}/cham_loi_giai_thich.csv")
display(ex[["khia_canh", "loi_giai_thich"]].head(5))
"""),
md("""
## Kết quả để gửi lại

Ô dưới in toàn bộ kết quả và đóng gói `ket_qua_gui_lai.zip` (không gồm embedding). Copy hết phần in ra gửi lại, kèm file zip.
"""),
code("""
def block(title, df):
    return f"\\n### {title}\\n" + df.to_string(index=False) + "\\n"

R = [f"# AspectRec — báo cáo chạy {time.strftime('%Y-%m-%d %H:%M')}",
     f"Gói dữ liệu {manifest['created']} · luật {manifest['lexicon_version']} · GPU {GPU} · "
     f"PPR {comps_te['ppr_l0'].backend} · tổng {(time.time() - T_START) / 60:.0f} phút"]
R.append(block("Phần 1: baseline trên validation", base.drop(columns="config").round(4)))
R.append("Chọn: " + json.dumps({m: (c["run"], c["best_epoch"]) for m, c in chosen.items()}))
R.append(block("Phần 2: tốt nhất theo NDCG@10 toàn bộ (validation)", best_all.reset_index()[["config"] + COLS].round(4)))
R.append(block("Phần 2: tốt nhất theo NDCG@10 nhóm thưa (validation)", best_sparse.reset_index()[["config"] + COLS].round(4)))
R.append("Trùng top-20 với Popularity: " + json.dumps({k: round(v, 3) for k, v in overlap.items()}, ensure_ascii=False))
R.append(block("Phần 3: Bảng 2 trên TEST", table2[["combo"] + COLS[1:]].round(4)))
R.append(block("Phần 3: bootstrap trên TEST (1.000 lần, theo người dùng)", boot.round(4)))
R.append(f"Demo: {'hợp lệ' if not errs else errs} · {recs.user_id.nunique()} người dùng · {len(ex)} lời giải thích để chấm")
report = "\\n".join(R)
open(f"{RUNS}/REPORT.md", "w", encoding="utf-8").write(report)

out_zip = f"{RUNS}/ket_qua_gui_lai.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{RUNS}/**/*", recursive=True):
        if os.path.isfile(f) and not f.endswith((".npy", ".zip")) and "users.txt" not in f and "items.txt" not in f:
            z.write(f, os.path.relpath(f, RUNS))
print(report)
print(f"\\nĐã đóng gói: {out_zip} ({os.path.getsize(out_zip) / 1e6:.1f} MB)")

# Đưa file kết quả ra chỗ dễ lấy
if ON_KAGGLE:
    shutil.copy(out_zip, f"{KAGGLE_OUT}/ket_qua_gui_lai.zip")
    shutil.copy(f"{RUNS}/REPORT.md", f"{KAGGLE_OUT}/REPORT.md")
    from IPython.display import FileLink, display as show
    os.chdir(KAGGLE_OUT)  # link tải tính theo thư mục của notebook
    print("Kaggle: file nằm ở tab Output (ket_qua_gui_lai.zip, REPORT.md). Nếu đang mở notebook, bấm link sau để tải:")
    show(FileLink("ket_qua_gui_lai.zip"))
else:
    print("Colab: file đã nằm trên Google Drive, thư mục aspectrec/runs/. Trình duyệt cũng sẽ tự tải một bản.")
    try:
        from google.colab import files as colab_files
        colab_files.download(out_zip)
    except Exception as e:  # tab đã đóng hoặc trình duyệt chặn tải: file vẫn còn trên Drive
        print("Không tự tải được (", e, "): lấy file trên Drive.")
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
Path("notebooks/aspectrec_pipeline.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", len(cells))

# ======================================================================================
# Notebook bổ sung: bootstrap cho các cấu hình đã chọn trên validation nhưng chưa kiểm định
# ======================================================================================
RESULTS = Path("results/kaggle_2026-12-12")
_b2 = pd.read_csv(RESULTS / "bang2_test.csv").set_index("combo")
_chk = ["ndcg@10 all", "recall@100 all", "ndcg@10 sparse", "recall@100 sparse", "hits@10 sparse"]
EMBED = {
    "manifest_created": json.load(open(RESULTS / "manifest.json", encoding="utf-8"))["created"],
    "params_val": json.load(open(RESULTS / "params_val.json", encoding="utf-8")),
    "lightgcn": json.load(open(RESULTS / "chosen_baselines.json", encoding="utf-8"))["lightgcn"],
    "bang2": {c: {m: float(_b2.loc[c, m]) for m in _chk} for c in ("A", "B", "E", "E@sparse")},
}
EMBED_SRC = json.dumps(EMBED, ensure_ascii=False, indent=1)

sup = [
md("""
# AspectRec: phân tích bổ sung trên test (khoảng 10–15 phút GPU)

Notebook này **không chọn lại tham số**. Tham số đã chọn trên validation và Bảng 2 của lần chạy chính (12/12/2026) được nhúng sẵn trong notebook. Embedding LightGCN lấy từ Output của lần chạy chính nếu có; nếu không thấy, notebook tự học lại LightGCN trên train + val với đúng cấu hình đã chọn (thêm khoảng 7 phút). Sau đó:

1. Kiểm tra lại: A, B, E phải ra đúng số của Bảng 2 lần chạy chính.
2. Chấm thêm trên test ba cấu hình đã chọn trên validation nhưng chưa có bootstrap: **E chọn theo nhóm thưa**, **B chọn theo nhóm thưa** và **PPR đứng riêng**.
3. Bootstrap các cặp: E@sparse − A, B@sparse − A, E@sparse − B@sparse (khía cạnh có giúp gì khi β lớn không), PPR − A, E − B, B@sparse − B.
4. Đo mức trùng top-20 giữa LightGCN, PPR và Popularity trên người dùng test (giả thuyết H2).

Vì các cặp này được thêm sau khi đã xem kết quả test, báo cáo phải ghi đây là **phân tích bổ sung**.

**Cách chạy trên Kaggle:**
1. *File → Import Notebook*, chọn file này.
2. Cột phải, *Add Input*: chỉ cần **Dataset** như lần trước. Gắn thêm Output của notebook chính thì đỡ được 7 phút học lại, nhưng không bắt buộc.
3. *Settings → Accelerator → GPU T4 x2*.
4. *Save Version → Save & Run All (Commit) → Save*. Chạy xong mở tab *Output*, tải `bo_sung_gui_lai.zip` và `REPORT_BO_SUNG.md`.

**Trên Colab:** để nguyên thư mục `MyDrive/aspectrec/runs/` của lần chạy chính, mở notebook này và *Run all*.
"""),
cells[1],  # ô cấu hình
cells[2],  # ô chuẩn bị: dùng chung với notebook chính
code("""
# ===== Kết quả lần chạy chính (nhúng sẵn) và embedding LightGCN trên train + val =====
import numpy as np
import pandas as pd
from aspectrec import cfdata, stageio
from aspectrec import evaluate as E
from aspectrec import pipeline as P
pd.set_option("display.width", 200)

MAIN = json.loads(r'''""" + EMBED_SRC + """''')
assert MAIN["manifest_created"] == manifest["created"], (
    "Dataset khác với gói dữ liệu của lần chạy chính: dùng đúng Dataset aspectrec_colab cũ")
OUT = f"{RUNS}/bo_sung"
os.makedirs(OUT, exist_ok=True)

def emb_ok(d):
    return all(os.path.exists(f"{d}/{x}") for x in ("emb_user.npy", "emb_item.npy", "users.txt", "items.txt"))

cands = [os.path.dirname(h) for h in glob.glob(f"{KAGGLE_IN}/**/lightgcn_test/emb_user.npy", recursive=True)] \\
    if ON_KAGGLE else [f"{RUNS}/lightgcn_test"]
cands.append(f"{RUNS}/lightgcn_test_bo_sung")  # bản học lại ở lần chạy trước của notebook này
EMB = next((d for d in cands if emb_ok(d)), None)
if EMB is None:
    if ON_KAGGLE:
        print("Không thấy embedding của lần chạy chính trong Input. Nội dung (rút gọn):")
        show_tree(KAGGLE_IN, 6)
    c, ep = MAIN["lightgcn"]["config"], MAIN["lightgcn"]["best_epoch"]
    print(f"Học lại LightGCN trên train + val: {c['layers']} lớp, lr {c['lr']}, reg {c['reg']}, {ep} epoch")
    EMB = f"{RUNS}/lightgcn_test_bo_sung"
    sh(f'python scripts/11_train_cf.py "{DATA}" --stage test --model {c["model"]} --dim {c["dim"]} '
       f'--layers {c["layers"]} --lr {c["lr"]} --reg {c["reg"]} --batch {c["batch"]} --seed {c["seed"]} '
       f'--epochs {ep} --no-early-stop --out "{EMB}"')
print("Embedding LightGCN:", EMB)
"""),
code("""
# ===== Chấm trên test với tham số đã chọn trên validation =====
T0 = time.time()
ba, bs = MAIN["params_val"]["best_all"], MAIN["params_val"]["best_sparse"]
params = {"A": ba["A"], "B": ba["B"], "E": ba["E"], "B@sparse": bs["B"], "E@sparse": bs["E"], "PPR": ba["PPR"]}
print({k: v["combo"] for k, v in params.items()})

data_te = cfdata.load(DATA, "test")
asp_te = stageio.load(f"{DATA}/stage_test", data_te)
lams = sorted({0.0} | {p["lam"] for p in params.values() if p.get("lam") is not None})
ks = sorted({p["k"] for p in params.values() if p.get("k") is not None})
comps = P.components(data_te, P.load_embeddings(EMB, data_te), asp_te,
                     lams=tuple(lams), ks=tuple(ks))
tab = P.table_from_params(params)
res, pu = P.run_grid(data_te, comps, tab, log=print)
res.to_csv(f"{OUT}/bang_bo_sung_test.csv", index=False)
pd.concat([d.assign(combo=c) for c, d in pu.items()]).to_csv(f"{OUT}/per_user_test_bo_sung.csv.gz", index=False)

# Kiểm tra lại với Bảng 2 của lần chạy chính
cur = res.set_index("combo")
repro = {c: max(abs(float(cur.loc[c, m]) - v) for m, v in MAIN["bang2"][c].items()) for c in MAIN["bang2"]}
print("Độ lệch lớn nhất so với Bảng 2 của lần chạy chính:", repro)
if max(repro.values()) > 1e-3:
    print("CHÚ Ý: lệch đáng kể so với lần chạy chính (thường do embedding học lại khác). Vẫn chạy tiếp; gửi lại kèm dòng này.")
COLS = ["combo", "ndcg@10 all", "recall@20 all", "recall@100 all", "ndcg@10 sparse", "recall@20 sparse",
        "recall@100 sparse", "hits@10 sparse", "median_best_rank sparse", "ndcg@10 dense", "recall@100 dense"]
display(res[COLS].round(4))
"""),
code("""
# ===== Bootstrap các cặp bổ sung =====
pairs = [("E@sparse", "A"), ("B@sparse", "A"), ("E@sparse", "B@sparse"), ("PPR", "A"), ("E", "B"), ("B@sparse", "B")]
boot = P.bootstrap(pu, pairs=pairs, metric_names=("ndcg@10", "recall@20", "recall@100"))
boot.to_csv(f"{OUT}/bootstrap_bo_sung.csv", index=False)
display(boot.round(5))
"""),
code("""
# ===== Mức trùng top-20 trên người dùng test (H2) =====
rng = np.random.default_rng(0)
us = rng.choice(data_te.eval_users, size=min(2000, len(data_te.eval_users)), replace=False)
lam_e = params["E"]["lam"]
fns = {"LightGCN": comps["lgcn"], "PPR λ=0": comps[P.ppr_key(0.0)],
       f"PPR λ={lam_e:g}": comps[P.ppr_key(lam_e)], "Popularity": E.popularity_scores(data_te)}
names = list(fns)
ov = pd.DataFrame(1.0, index=names, columns=names)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        ov.loc[a, b] = ov.loc[b, a] = P.topk_overlap(fns[a], fns[b], data_te, us)
ov.to_csv(f"{OUT}/trung_top20_test.csv")
display(ov.round(3))
print(f"Xong sau {(time.time() - T0) / 60:.0f} phút")
"""),
code("""
R = [f"# AspectRec — phân tích bổ sung {time.strftime('%Y-%m-%d %H:%M')}",
     f"Gói dữ liệu {manifest['created']} · GPU {GPU} · PPR {comps['ppr_l0'].backend} · "
     f"tổng {(time.time() - T_START) / 60:.0f} phút",
     "Tham số (chọn trên validation): " + json.dumps({k: v["combo"] for k, v in params.items()}),
     "Độ lệch so với lần chạy chính: " + json.dumps(repro),
     "\\n### Bảng test\\n" + res[COLS].round(4).to_string(index=False),
     "\\n### Bootstrap (1.000 lần, theo người dùng)\\n" + boot.round(5).to_string(index=False),
     "\\n### Trùng top-20 (2.000 người dùng test)\\n" + ov.round(3).to_string()]
report = "\\n".join(R)
open(f"{OUT}/REPORT_BO_SUNG.md", "w", encoding="utf-8").write(report)
out_zip = f"{RUNS}/bo_sung_gui_lai.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/*"):
        z.write(f, os.path.basename(f))
print(report)
if ON_KAGGLE:
    shutil.copy(out_zip, f"{KAGGLE_OUT}/bo_sung_gui_lai.zip")
    shutil.copy(f"{OUT}/REPORT_BO_SUNG.md", f"{KAGGLE_OUT}/REPORT_BO_SUNG.md")
    from IPython.display import FileLink, display as show
    os.chdir(KAGGLE_OUT)  # link tải tính theo thư mục của notebook
    show(FileLink("bo_sung_gui_lai.zip"))
else:
    try:
        from google.colab import files as colab_files
        colab_files.download(out_zip)
    except Exception as e:
        print("Không tự tải được (", e, "): lấy file trên Drive, thư mục aspectrec/runs/.")
"""),
]
nb2 = {**nb, "cells": sup}
Path("notebooks/aspectrec_bo_sung.ipynb").write_text(json.dumps(nb2, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok bổ sung", len(sup))

# ======================================================================================
# Thí nghiệm 2, giai đoạn validation (R02, R03, R07): không đụng tới test 2
# ======================================================================================
_fv = pd.read_csv(RESULTS / "fusion_val_all.csv").set_index("combo")
_bs = pd.read_csv(RESULTS / "bo_sung" / "bang_bo_sung_test.csv").set_index("combo")
_pv = json.load(open(RESULTS / "params_val.json", encoding="utf-8"))
_ref_combos = ["A", _pv["best_sparse"]["B"]["combo"], _pv["best_all"]["E"]["combo"]]
TN2 = {
    "params_val": _pv,
    "lightgcn": EMBED["lightgcn"],
    "val_seed0": {c: {m: float(_fv.loc[c, m]) for m in ("ndcg@10 all", "recall@100 sparse")} for c in _ref_combos},
    "test_seed0": {**EMBED["bang2"],
                   "B@sparse": {m: float(_bs.loc["B@sparse", m]) for m in _chk}},
}
TN2_SRC = json.dumps(TN2, ensure_ascii=False, indent=1)

tn2 = [
md("""
# AspectRec, thí nghiệm 2: giai đoạn validation (khoảng 2,5 giờ GPU)

Notebook này chuẩn bị số liệu cho ba việc của thí nghiệm 2 (`docs/KE_HOACH_THI_NGHIEM_2.md`). **Nó không đọc tập test 2 (tháng 4/2023).**

| Phần | Việc | Dùng cho |
| --- | --- | --- |
| 1 | Học LightGCN trên train với 3 seed (0, 1, 2), cùng cấu hình đã chọn ở đợt 1, có dừng sớm theo validation | R03 |
| 2 | Với mỗi seed, chấm lưới gộp điểm trên validation với β mở rộng thêm 2 và 4; lưu chỉ số theo từng người dùng của A, B, PPR | R02, R07 |
| 3 | Học lại LightGCN trên train + val với 3 seed (50 epoch như đợt 1), chấm A, B, B\\*, E, E\\* trên test 1 với **tham số đã chốt ở đợt 1** | R03 |

Phần 3 chấm lại test 1 nhưng không chọn gì từ kết quả đó, nên vẫn hợp lệ. Báo cáo phải ghi đây là phân tích độ ổn định.

Seed 0 phải ra đúng số của đợt 1 (hai lần chạy trước khớp từng chữ số). Nếu lệch, notebook in dòng **CHÚ Ý** rồi vẫn chạy tiếp.

**Cách chạy trên Kaggle:** *File → Import Notebook*, chọn file này. *Add Input*: Dataset `aspectrec_colab` **bản mới** (có thêm `stage_test2`; bản cũ cũng chạy được). *Settings → Accelerator → GPU T4 x2*. *Save Version → Save & Run All (Commit) → Save*. Chạy xong vào tab *Output*, tải `tn2_val_gui_lai.zip` và `REPORT_TN2_VAL.md`. Nếu phiên chạy báo lỗi, mở tab *Logs* của phiên bản đó và gửi lại đoạn cuối.
"""),
cells[1], cells[2], cells[3], cells[4],
code("""
# ===== Tham số đã chốt ở đợt 1 (nhúng sẵn) =====
import pandas as pd
from aspectrec import cfdata, stageio
from aspectrec import pipeline as P
pd.set_option("display.width", 220)

REF = json.loads(r'''""" + TN2_SRC + """''')
SEEDS = (0, 1, 2)
OUT = f"{RUNS}/tn2_val"
os.makedirs(OUT, exist_ok=True)
C = REF["lightgcn"]["config"]

def lg_args(seed, epochs=None):
    a = (f"--model lightgcn --dim {C['dim']} --layers {C['layers']} --lr {C['lr']} --reg {C['reg']} "
         f"--batch {C['batch']} --seed {seed}")
    return a + (f" --epochs {epochs} --no-early-stop" if epochs else "")

def run11(name, args, stage="val"):
    out = f"{RUNS}/{name}"
    if os.path.exists(f"{out}/emb_user.npy") and os.path.exists(f"{out}/run.json"):
        print("Đã có, bỏ qua:", name)
        return out
    print("=" * 25, name, "=" * 25)
    sh(f'python scripts/11_train_cf.py "{DATA}" --stage {stage} {args} --out "{out}"')
    return out

def warn_if_off(label, got, ref, tol=1e-4):
    diff = max(abs(got[k] - v) for k, v in ref.items())
    print(f"{label}: lệch lớn nhất {diff:.2e}")
    if diff > tol:
        print(f"CHÚ Ý: {label} lệch so với đợt 1. Vẫn chạy tiếp; gửi lại kèm dòng này.")
    return diff

REPRO = {}
"""),
md("""
## Phần 1. LightGCN trên train, 3 seed (R03)
"""),
code("""
T1 = time.time()
val_runs = {s: run11(f"lgcn_val_seed{s}", lg_args(s)) for s in SEEDS}
rows = []
for s, d in val_runs.items():
    r = json.load(open(f"{d}/run.json", encoding="utf-8"))
    sm = {x["group"]: x for x in r["summary"]}
    rows.append({"seed": s, "best_epoch": r["best_epoch"], "ndcg@10 all": sm["all"]["ndcg@10"],
                 "recall@100 sparse": sm["sparse"]["recall@100"], "phút": round(r["seconds"] / 60, 1)})
lg_val = pd.DataFrame(rows)
lg_val.to_csv(f"{OUT}/lightgcn_val_seeds.csv", index=False)
display(lg_val.round(4))
print(f"Phần 1 xong sau {(time.time() - T1) / 60:.0f} phút")
"""),
md("""
## Phần 2. Lưới gộp điểm trên validation, β mở rộng (R02, R07)

Lưới như đợt 1 nhưng β ∈ {0.1; 0.3; 0.5; 1; 2; 4}. Notebook **không** chọn β: các chiến lược chọn và hệ số α được tính trên máy theo giao thức (`results/thi_nghiem_2/giao_thuc.md`).
"""),
code("""
T2 = time.time()
GRID2 = {**P.GRID, "beta": (0.1, 0.3, 0.5, 1.0, 2.0, 4.0)}
table = P.combo_table(GRID2)
KEEP = [c for c in table.combo if c == "A" or c.startswith("B|") or c == "PPR|lam0"]
print(f"{len(table)} tổ hợp; lưu chỉ số theo người dùng cho {len(KEEP)} tổ hợp: {KEEP}")
data_val = cfdata.load(DATA, "val")
asp_val = stageio.load(f"{DATA}/stage_val", data_val)
grids = {}
for s in SEEDS:
    f = f"{OUT}/fusion_val_seed{s}.csv"
    if not os.path.exists(f):
        print(f"--- seed {s} ---")
        comps = P.components(data_val, P.load_embeddings(val_runs[s], data_val), asp_val)
        res, pu = P.run_grid(data_val, comps, table, log=print)
        pd.concat([pu[c].assign(combo=c) for c in KEEP]).to_csv(f"{OUT}/per_user_val_seed{s}.csv.gz", index=False)
        res.to_csv(f, index=False)
        del comps, pu
    grids[s] = pd.read_csv(f).set_index("combo")
g0 = grids[0]
REPRO["val seed 0"] = warn_if_off(
    "Validation seed 0", {(c, m): float(g0.loc[c, m]) for c, d in REF["val_seed0"].items() for m in d},
    {(c, m): v for c, d in REF["val_seed0"].items() for m, v in d.items()})
B_COLS = ["ndcg@10 all", "ndcg@10 dense", "recall@100 sparse", "hits@10 sparse"]
curve = pd.concat([grids[s].loc[["A"] + [c for c in grids[s].index if c.startswith("B|beta") and c.endswith("|lam0")],
                                B_COLS].assign(seed=s) for s in SEEDS])
curve.to_csv(f"{OUT}/duong_beta_val.csv")
display(curve.round(4))
print(f"Phần 2 xong sau {(time.time() - T2) / 60:.0f} phút")
"""),
md("""
## Phần 3. Chấm lại test 1 với 3 seed, tham số đã chốt (R03)
"""),
code("""
T3 = time.time()
ba, bs = REF["params_val"]["best_all"], REF["params_val"]["best_sparse"]
params = {"A": ba["A"], "B": ba["B"], "B@sparse": bs["B"], "E": ba["E"], "E@sparse": bs["E"]}
print({k: v["combo"] for k, v in params.items()})
tab = P.table_from_params(params)
data_te = cfdata.load(DATA, "test")
asp_te = stageio.load(f"{DATA}/stage_test", data_te)
lams = tuple(sorted({0.0} | {p["lam"] for p in params.values() if p.get("lam") is not None}))
ks = tuple(sorted({p["k"] for p in params.values() if p.get("k") is not None}))
METRICS = ["ndcg@10 all", "recall@20 all", "recall@100 all", "recall@100 sparse", "ndcg@10 dense", "hits@10 sparse"]
rows = []
for s in SEEDS:
    f = f"{OUT}/test1_seed{s}.csv"
    if not os.path.exists(f):
        d = run11(f"lgcn_test_seed{s}", lg_args(s, REF["lightgcn"]["best_epoch"]), stage="test")
        comps = P.components(data_te, P.load_embeddings(d, data_te), asp_te, lams=lams, ks=ks)
        res, pu = P.run_grid(data_te, comps, tab, log=None)
        pd.concat([x.assign(combo=c) for c, x in pu.items()]).to_csv(f"{OUT}/per_user_test1_seed{s}.csv.gz", index=False)
        res.to_csv(f, index=False)
        del comps, pu
    t = pd.read_csv(f).set_index("combo")
    for name, p in params.items():
        v = grids[s].loc[p["combo"]]
        rows.append({"seed": s, "config": name, "stage": "val", **{m: float(v[m]) for m in METRICS}})
        rows.append({"seed": s, "config": name, "stage": "test1", **{m: float(t.loc[name, m]) for m in METRICS}})
stab = pd.DataFrame(rows)
stab.to_csv(f"{OUT}/on_dinh_seed_dai.csv", index=False)
t0 = pd.read_csv(f"{OUT}/test1_seed0.csv").set_index("combo")
REPRO["test1 seed 0"] = warn_if_off(
    "Test 1 seed 0", {(c, m): float(t0.loc[c, m]) for c, d in REF["test_seed0"].items() for m in d},
    {(c, m): v for c, d in REF["test_seed0"].items() for m, v in d.items()})
agg = stab.groupby(["stage", "config"])[METRICS].agg(["mean", "std"])
agg.columns = [f"{m} {s}" for m, s in agg.columns]
agg = agg.reset_index()
agg.to_csv(f"{OUT}/on_dinh_seed_tong_hop.csv", index=False)
rank = stab.assign(hang=stab.groupby(["stage", "seed"])["ndcg@10 all"].rank(ascending=False).astype(int))
rank = rank.pivot_table(index=["stage", "config"], columns="seed", values="hang").reset_index()
rank.to_csv(f"{OUT}/thu_hang_theo_seed.csv", index=False)
display(agg.round(5))
display(rank)
print(f"Phần 3 xong sau {(time.time() - T3) / 60:.0f} phút")
"""),
code("""
R = [f"# AspectRec, thí nghiệm 2: giai đoạn validation · {time.strftime('%Y-%m-%d %H:%M')}",
     f"Gói dữ liệu {manifest['created']} · luật {manifest['lexicon_version']} · GPU {GPU} · "
     f"tổng {(time.time() - T_START) / 60:.0f} phút",
     "Độ lệch so với đợt 1 (seed 0): " + json.dumps(REPRO),
     "\\n### LightGCN trên train theo seed\\n" + lg_val.round(4).to_string(index=False),
     "\\n### Đường β trên validation (B, λ = 0)\\n" + curve.round(4).to_string(),
     "\\n### Độ ổn định theo seed (mean, std)\\n" + agg.round(5).to_string(index=False),
     "\\n### Thứ hạng theo NDCG@10 toàn bộ\\n" + rank.to_string(index=False)]
report = "\\n".join(R)
open(f"{OUT}/REPORT_TN2_VAL.md", "w", encoding="utf-8").write(report)
for s in SEEDS:  # kèm run.json của từng lần học, không kèm embedding
    for st in ("val", "test"):
        f = f"{RUNS}/lgcn_{st}_seed{s}/run.json"
        if os.path.exists(f):
            shutil.copy(f, f"{OUT}/run_lgcn_{st}_seed{s}.json")
out_zip = f"{RUNS}/tn2_val_gui_lai.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/*"):
        z.write(f, os.path.basename(f))
print(report)
print(f"\\nĐã đóng gói: {out_zip} ({os.path.getsize(out_zip) / 1e6:.1f} MB)")
if ON_KAGGLE:
    shutil.copy(out_zip, f"{KAGGLE_OUT}/tn2_val_gui_lai.zip")
    shutil.copy(f"{OUT}/REPORT_TN2_VAL.md", f"{KAGGLE_OUT}/REPORT_TN2_VAL.md")
    from IPython.display import FileLink, display as show
    os.chdir(KAGGLE_OUT)
    show(FileLink("tn2_val_gui_lai.zip"))
else:
    try:
        from google.colab import files as colab_files
        colab_files.download(out_zip)
    except Exception as e:
        print("Không tự tải được (", e, "): lấy file trên Drive, thư mục aspectrec/runs/.")
"""),
]
nb3 = {**nb, "cells": tn2}
Path("notebooks/aspectrec_tn2_validation.ipynb").write_text(json.dumps(nb3, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
print("ok thí nghiệm 2 validation", len(tn2))

# ======================================================================================
# Thí nghiệm 2, chạy test 2 một lần (R10). Chỉ sinh khi giao thức đã đóng băng.
# ======================================================================================
import os  # noqa: E402
import subprocess  # noqa: E402

TN2_DIR = Path("results/thi_nghiem_2")
TN2_PARAMS = Path(os.environ.get("TN2_PARAMS", TN2_DIR / "tham_so_chot.json"))
TN2_DRAFT_OUT = os.environ.get("TN2_DRAFT_OUT")  # chỉ để giả lập: ghi bản nháp ra chỗ khác, notebook tự chặn trên Kaggle
REQUIRED = ("A", "B", "B-new", "E-new", "PPR")


def check_params(p: dict) -> list[str]:
    errs = []
    cfgs = p.get("configs", {})
    errs += [f"configs thiếu {c}" for c in REQUIRED if c not in cfgs]
    for name, c in cfgs.items():
        errs += [f"configs.{name}.{k} chưa điền" for k, v in c.items() if v is None]
        errs += [f"configs.{name}.beta_by_group.{g} chưa điền" for g, v in (c.get("beta_by_group") or {}).items()
                 if v is None]
    names = set(cfgs) | {"POP"}
    errs += [f"cặp {x} − {y} có cấu hình không tồn tại" for x, y in p.get("pairs", []) if x not in names or y not in names]
    if p.get("profile_variant", "goc") != "goc":
        errs.append(f"biến thể hồ sơ {p['profile_variant']!r} chưa có code: thêm vào stageio rồi sửa generator")
    if p.get("explain_model") not in cfgs:
        errs.append("explain_model phải là một cấu hình trong configs")
    if any(v is None for v in p.get("lightgcn", {}).values()) or "lightgcn" not in p:
        errs.append("lightgcn chưa điền đủ")
    return errs


def frozen_info() -> dict:
    """Kiểm tra giao thức đã đóng băng: không còn ô trống, giao thức và tham số đã commit, không sửa dở."""
    proto = (TN2_DIR / "giao_thuc.md").read_text(encoding="utf-8")
    errs = ["giao_thuc.md còn ô [CHƯA ĐIỀN]"] if "[CHƯA ĐIỀN]" in proto else []
    files = [str(TN2_DIR / "giao_thuc.md"), str(TN2_PARAMS)]
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *files], capture_output=True, text=True).stdout
    if dirty.strip():
        errs.append("giao_thuc.md hoặc tham_so_chot.json chưa commit:\n" + dirty)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"errors": errs, "commit": head}


if not TN2_PARAMS.exists():
    print(f"Chưa có {TN2_PARAMS}: bỏ qua notebook test 2 (R10 tạo file này từ tham_so_chot.mau.json)")
else:
    TP = json.loads(TN2_PARAMS.read_text(encoding="utf-8"))
    TP = {k: v for k, v in TP.items() if not k.startswith("_")}
    perr = check_params(TP)
    if perr:
        raise SystemExit("Tham số test 2 chưa hợp lệ:\n- " + "\n- ".join(perr))
    fz = frozen_info()
    if fz["errors"] and not TN2_DRAFT_OUT:
        raise SystemExit("Chưa sinh notebook test 2 vì giao thức chưa đóng băng:\n- " + "\n- ".join(fz["errors"]))
    FROZEN = {"draft": bool(TN2_DRAFT_OUT), "commit": fz["commit"], "params": TP,
              "created": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    FROZEN_SRC = json.dumps(FROZEN, ensure_ascii=False, indent=1)
    t2 = [
md("""
# AspectRec, thí nghiệm 2: chạy test 2 (tháng 4/2023), **một lần duy nhất**

Notebook này được sinh sau khi giao thức `results/thi_nghiem_2/giao_thuc.md` đã đóng băng. Mọi tham số được nhúng sẵn và ghi kèm mã commit của giao thức. **Không sửa tham số trong notebook, không chạy lại để "thử".** Nếu một ô báo lỗi, gửi lại thông báo lỗi; chỉ chạy lại khi lỗi nằm ở hạ tầng (mất GPU, hết giờ), không phải vì kết quả.

Notebook làm các việc sau:
1. Học LightGCN trên train + val + test (đến 31/3/2023) với cấu hình đã chốt; chạy Popularity.
2. Chấm A, B, B-new, E-new, B-adapt (nếu có), PPR trên test 2; bootstrap các cặp đã đăng ký trước.
3. Đo mức trùng top-20 với Popularity, xuất 60 lời giải thích cho R09.

**Cách chạy trên Kaggle:** *File → Import Notebook*, chọn file này. *Add Input*: Dataset `aspectrec_colab` bản có `stage_test2` và đúng phiên bản luật đã chốt. *GPU T4 x2*. *Save Version → Save & Run All (Commit)*. Chạy xong tải `tn2_test_gui_lai.zip` và `REPORT_TN2_TEST.md` ở tab *Output*.
"""),
cells[1], cells[2], cells[3], cells[4],
code("""
# ===== Tham số đã đóng băng (nhúng sẵn) và các kiểm tra trước khi chạm vào test 2 =====
import numpy as np
import pandas as pd
from aspectrec import cfdata, stageio
from aspectrec import evaluate as E
from aspectrec import pipeline as P
pd.set_option("display.width", 220)

FROZEN = json.loads(r'''""" + FROZEN_SRC + """''')
if FROZEN["draft"] and not os.environ.get("ASPECTREC_SIM"):
    raise RuntimeError("Đây là BẢN NHÁP để giả lập, không được chạy trên dữ liệu thật. Sinh lại notebook sau khi "
                       "giao thức đã đóng băng.")
TP = FROZEN["params"]
if not hasattr(P, "adaptive_beta"):
    raise RuntimeError("Gói dữ liệu chứa mã nguồn cũ (chưa có β thích ứng): dựng lại gói bằng "
                       "scripts/12_prepare_colab.py từ nhánh main mới nhất rồi tải lên Dataset bản mới.")
if manifest.get("lexicon_version") != TP["lexicon_version"]:
    raise RuntimeError(f"Gói dữ liệu dùng luật {manifest.get('lexicon_version')}, giao thức chốt "
                       f"{TP['lexicon_version']}: dựng lại gói bằng scripts/12_prepare_colab.py")
need2 = [f"{DATA}/interactions_test2.csv.gz"] + [f"{DATA}/stage_test2/{f}" for f in
         ("user_aspect.csv.gz", "item_aspect.csv.gz", "review_aspects.csv.gz")]
miss = [f for f in need2 if not os.path.exists(f)]
if miss:
    raise FileNotFoundError(f"Gói dữ liệu thiếu phần test 2: {miss}. Dùng gói dựng sau khi chạy scripts/15.")
OUT = f"{RUNS}/tn2_test"
os.makedirs(OUT, exist_ok=True)
print("Giao thức đóng băng ở commit", FROZEN["commit"], "| sinh lúc", FROZEN["created"])
print("Cấu hình:", json.dumps(TP["configs"], ensure_ascii=False))

def run11(name, args, stage):
    out = f"{RUNS}/{name}"
    if os.path.exists(f"{out}/summary.csv"):
        print("Đã có, bỏ qua:", name)
        return out
    print("=" * 25, name, "=" * 25)
    sh(f'python scripts/11_train_cf.py "{DATA}" --stage {stage} {args} --out "{out}"')
    return out
"""),
code("""
T1 = time.time()
L = TP["lightgcn"]
lg = run11("lgcn_test2", f"--model lightgcn --dim {L['dim']} --layers {L['layers']} --lr {L['lr']} --reg {L['reg']} "
                         f"--batch {L['batch']} --seed {L['seed']} --epochs {L['epochs']} --no-early-stop", "test2")
pop = run11("pop_test2", "--model pop", "test2")
data = cfdata.load(DATA, "test2")
asp = stageio.load(f"{DATA}/stage_test2", data)
print(json.dumps(data.info, ensure_ascii=False, default=int))
cfgs = TP["configs"]
lams = tuple(sorted({0.0} | {c["lam"] for c in cfgs.values() if c.get("lam") is not None}))
ks = tuple(sorted({c["k"] for c in cfgs.values() if c.get("k") is not None})) or (3,)
comps = P.components(data, P.load_embeddings(lg, data), asp, lams=lams, ks=ks)
tab = P.table_from_params(cfgs, data=data)
res, pu = P.run_grid(data, comps, tab, log=print)
pu_pop = pd.read_csv(f"{pop}/per_user.csv.gz")
table = pd.concat([pd.DataFrame([{"combo": "POP", "config": "POP", **P._wide(pd.read_csv(f"{pop}/summary.csv"))}]),
                   res], ignore_index=True)
table.to_csv(f"{OUT}/bang_test2.csv", index=False)
per_model = {**pu, "POP": pu_pop}
pd.concat([d.assign(combo=c) for c, d in per_model.items()]).to_csv(f"{OUT}/per_user_test2.csv.gz", index=False)
boot = P.bootstrap(per_model, pairs=[tuple(x) for x in TP["pairs"]],
                   metric_names=("ndcg@10", "recall@20", "recall@100"))
boot.to_csv(f"{OUT}/bootstrap_test2.csv", index=False)
COLS = ["combo", "ndcg@10 all", "recall@20 all", "recall@100 all", "ndcg@10 sparse", "recall@100 sparse",
        "hits@10 sparse", "median_best_rank sparse", "ndcg@10 dense", "recall@100 dense"]
display(table[[c for c in COLS if c in table.columns]].round(4))
display(boot.round(5))
print(f"Chấm test 2 xong sau {(time.time() - T1) / 60:.0f} phút")
"""),
code("""
# ===== Trùng top-20 với Popularity, 60 lời giải thích cho R09 =====
rng = np.random.default_rng(0)
us = rng.choice(data.eval_users, size=min(2000, len(data.eval_users)), replace=False)
popf = E.popularity_scores(data)
overlap = {"LightGCN": P.topk_overlap(comps["lgcn"], popf, data, us)}
for lam in lams:
    overlap[f"PPR λ={lam:g}"] = P.topk_overlap(comps[P.ppr_key(lam)], popf, data, us)
json.dump(overlap, open(f"{OUT}/trung_top20_pop.json", "w"), indent=2, ensure_ascii=False)
print("Trùng top-20 với Popularity:", {k: round(v, 3) for k, v in overlap.items()})
em = TP["explain_model"]
w_em = tab.set_index("combo").loc[em, "weights"]
users_ex = P.demo_users(data, 300)
recs = P.demo_recs(data, comps, {em: w_em}, users_ex)
ex = P.explanation_sample(f"{OUT}/cham_loi_giai_thich_test2.csv", recs, f"{DATA}/stage_test2", model=em,
                          n=TP["n_explanations"])
print(f"Đã lấy {len(ex)} lời giải thích của {em} để chấm (R09)")
"""),
code("""
R = [f"# AspectRec, thí nghiệm 2: TEST 2 · {time.strftime('%Y-%m-%d %H:%M')}",
     f"Giao thức đóng băng ở commit {FROZEN['commit']} · gói dữ liệu {manifest['created']} · luật "
     f"{manifest['lexicon_version']} · GPU {GPU} · PPR {comps['ppr_l0'].backend} · "
     f"tổng {(time.time() - T_START) / 60:.0f} phút",
     "Dữ liệu: " + json.dumps(data.info, ensure_ascii=False, default=int),
     "\\n### Bảng test 2\\n" + table[[c for c in COLS if c in table.columns]].round(4).to_string(index=False),
     "\\n### Bootstrap (1.000 lần, theo người dùng; các cặp đăng ký trước)\\n" + boot.round(5).to_string(index=False),
     "\\nTrùng top-20 với Popularity: " + json.dumps({k: round(v, 3) for k, v in overlap.items()}, ensure_ascii=False),
     f"Lời giải thích để chấm: {len(ex)}"]
report = "\\n".join(R)
open(f"{OUT}/REPORT_TN2_TEST.md", "w", encoding="utf-8").write(report)
json.dump(FROZEN, open(f"{OUT}/tham_so_da_dong_bang.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for f, name in ((f"{lg}/run.json", "run_lgcn_test2.json"), (f"{pop}/summary.csv", "pop_test2_summary.csv")):
    if os.path.exists(f):
        shutil.copy(f, f"{OUT}/{name}")
out_zip = f"{RUNS}/tn2_test_gui_lai.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/*"):
        z.write(f, os.path.basename(f))
print(report)
print(f"\\nĐã đóng gói: {out_zip} ({os.path.getsize(out_zip) / 1e6:.1f} MB)")
if ON_KAGGLE:
    shutil.copy(out_zip, f"{KAGGLE_OUT}/tn2_test_gui_lai.zip")
    shutil.copy(f"{OUT}/REPORT_TN2_TEST.md", f"{KAGGLE_OUT}/REPORT_TN2_TEST.md")
    from IPython.display import FileLink, display as show
    os.chdir(KAGGLE_OUT)
    show(FileLink("tn2_test_gui_lai.zip"))
else:
    try:
        from google.colab import files as colab_files
        colab_files.download(out_zip)
    except Exception as e:
        print("Không tự tải được (", e, "): lấy file trên Drive, thư mục aspectrec/runs/.")
"""),
    ]
    nb4 = {**nb, "cells": t2}
    dest = Path(TN2_DRAFT_OUT) if TN2_DRAFT_OUT else Path("notebooks/aspectrec_tn2_test2.ipynb")
    dest.write_text(json.dumps(nb4, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ok test 2", "(BẢN NHÁP)" if TN2_DRAFT_OUT else "", dest, len(t2))
