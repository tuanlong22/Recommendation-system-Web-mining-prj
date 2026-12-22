"""Baseline B1–B3 (mục 7.1): Popularity, BPR-MF, LightGCN; baseline 2025 (R12): LightCCF, CAGED.
Chấm theo nhóm bằng aspectrec.evaluate.

Dùng:
  python scripts/11_train_cf.py <split_dir> --model pop --out runs/pop_val
  python scripts/11_train_cf.py <split_dir> --model lightgcn --layers 3 --lr 1e-3 --reg 1e-4 --out runs/lgcn3_val
  # Học lại trên train + val với số epoch đã chọn, chấm test (chỉ một lần, mục 3.3):
  python scripts/11_train_cf.py <split_dir> --stage test --model lightgcn --layers 3 --epochs 85 --no-early-stop \
      --out runs/lgcn3_test
  # R12: LightCCF (τ, α) và CAGED (ε, β); CAGED học lại phải kèm lịch cập nhật đồ thị ghi ở run.json validation
  python scripts/11_train_cf.py <split_dir> --model lightccf --tau 0.24 --ssl-lambda 1 --out runs/lccf_val
  python scripts/11_train_cf.py <split_dir> --model caged --caged-eps 0.01 --caged-beta 1 --out runs/caged_val
  python scripts/11_train_cf.py <split_dir> --stage test --model caged --epochs 45 --no-early-stop \
      --caged-updates 5,10,15 --out runs/caged_test

<split_dir> chứa interactions_{train,val,test}.csv.gz (xuất bằng scripts/11a_export_colab.py) hoặc .pkl.
Popularity chạy được trên máy không có torch. BPR-MF và LightGCN cần torch (Colab).

Đầu ra trong --out:
  summary.csv             chỉ số theo nhóm all / sparse / dense / unseen
  per_user.csv.gz         chỉ số theo (người dùng, nhóm), dùng cho bootstrap (mục 8.3)
  emb_user.npy, emb_item.npy, users.txt, items.txt   embedding cuối, dùng để gộp điểm (mục 7.2)
  history.csv, run.json   loss và chỉ số theo epoch; cấu hình, epoch tốt nhất, thông tin dữ liệu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aspectrec import cfdata  # noqa: E402
from aspectrec import evaluate as E  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_dir")
    ap.add_argument("--stage", choices=list(cfdata.STAGES), default="val")
    ap.add_argument("--model", choices=["pop", "bpr", "lightgcn", "lightccf", "caged"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.25, help="LightCCF: nhiệt độ của loss NA")
    ap.add_argument("--ssl-lambda", type=float, default=1.0, help="LightCCF: trọng số α của loss NA")
    ap.add_argument("--caged-eps", type=float, default=1e-2, help="CAGED: hệ số động lượng ε")
    ap.add_argument("--caged-lr", type=float, default=5e-4, help="CAGED: learning rate của VAE")
    ap.add_argument("--caged-scvar", type=float, default=1.0, help="CAGED: hệ số λ của lỗi tái tạo trong trọng số")
    ap.add_argument("--caged-beta", type=float, default=1.0, help="CAGED: hệ số β của KL trong trọng số")
    ap.add_argument("--caged-updates", default=None,
                    help="CAGED khi --no-early-stop: các epoch cập nhật đồ thị, cách nhau bằng dấu phẩy ('' = không)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = cfdata.load(a.split_dir, a.stage)
    print(f"Giai đoạn {a.stage}: {data.n_users:,} người dùng · {data.n_items:,} sản phẩm · "
          f"{len(data.train_u):,} cặp học · {len(data.eval_users):,} người dùng được chấm")
    if a.stage in ("test", "test2"):
        print(f"CHÚ Ý: đang chấm trên {a.stage.upper()}. Chỉ chạy khi đã chốt cấu hình trên validation (mục 3.3).")
    run = {"model": a.model, "stage": a.stage, "data": data.info, "cutoff": data.cutoff}

    if a.model == "pop":
        score_fn = E.popularity_scores(data)
    else:
        if a.stage in ("test", "test2") and not a.no_early_stop:
            sys.exit("Giai đoạn test phải dùng --no-early-stop và --epochs = epoch tốt nhất trên validation "
                     "(early stopping trên test là dùng test để chọn mô hình).")
        from aspectrec import cf  # cần torch

        upd = None if a.caged_updates is None else tuple(int(x) for x in a.caged_updates.split(",") if x.strip())
        cfg = cf.TrainConfig(model=a.model, dim=a.dim, layers=a.layers, lr=a.lr, reg=a.reg, batch=a.batch,
                             epochs=a.epochs, eval_every=a.eval_every, patience=a.patience,
                             early_stop=not a.no_early_stop, seed=a.seed, tau=a.tau, ssl_lambda=a.ssl_lambda,
                             caged_eps=a.caged_eps, caged_lr=a.caged_lr, caged_scvar=a.caged_scvar,
                             caged_beta=a.caged_beta, caged_updates=upd)
        res = cf.train(cfg, data)
        np.save(out / "emb_user.npy", res["user_emb"])
        np.save(out / "emb_item.npy", res["item_emb"])
        (out / "users.txt").write_text("\n".join(data.users), encoding="utf-8")
        (out / "items.txt").write_text("\n".join(data.items), encoding="utf-8")
        pd.DataFrame(res["history"]).to_csv(out / "history.csv", index=False)
        run.update({"config": res["config"], "best_epoch": res["best_epoch"]})
        if "caged_updates" in res:
            run["caged_updates"] = res["caged_updates"]
        score_fn = cf.dot_scores(res["user_emb"], res["item_emb"])

    summ, pu = E.evaluate(score_fn, data)
    summ.to_csv(out / "summary.csv", index=False)
    pu.to_csv(out / "per_user.csv.gz", index=False)
    run["seconds"] = round(time.time() - t0, 1)
    run["summary"] = summ.to_dict(orient="records")
    (out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    with pd.option_context("display.width", 200):
        print(summ.round(4).to_string(index=False))
    print(f"Xong sau {run['seconds']}s. Kết quả trong {out}")


if __name__ == "__main__":
    main()
