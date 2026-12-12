"""Chấm Opinion Mining trên tập gold của nhóm (mục 4.4) và tính Cohen's kappa giữa hai người gán.

Dùng: python scripts/09_eval_gold.py gold --split dev|test|all
  gold/nhan_A.xlsx  nhãn cuối (sau khi thống nhất)          — bắt buộc
  gold/nhan_B.xlsx  nhãn của người thứ hai (50 review chung)  — tùy chọn, để tính kappa
Đầu ra: in bảng chỉ số; ghi gold/ket_qua_<split>.json và gold/loi_<split>.csv (danh sách lỗi để phân tích).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aspectrec import gold as G  # noqa: E402
from aspectrec import opinion  # noqa: E402
from aspectrec.aspects import ASPECTS, LEXICON_VERSION  # noqa: E402


def predict(reviews: pd.DataFrame) -> pd.DataFrame:
    lex = opinion.load_lexicon()
    rows = []
    for r in reviews.itertuples(index=False):
        doc = f"{r.title}.\n{r.text}" if isinstance(r.title, str) and r.title else str(r.text)
        for o in opinion.analyze(doc, lex).opinions:
            rows.append((r.review_id, o.aspect, o.polarity, o.evidence))
    return pd.DataFrame(rows, columns=["review_id", "aspect", "polarity", "evidence"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold_dir")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    a = ap.parse_args()
    gd = Path(a.gold_dir)
    reviews = pd.read_csv(gd / "gold_reviews.csv", dtype={"review_id": str})
    if a.split != "all":
        reviews = reviews[reviews.split == a.split]
    if a.split == "test":
        print("LƯU Ý: tập test chỉ chấm một lần sau khi chốt luật. Không sửa luật theo kết quả này.\n")

    labeled = set(G.labeled_ids(gd / "nhan_A.xlsx"))
    gold_a = G.read_labels(gd / "nhan_A.xlsx")
    done = set(gold_a.review_id)
    ids = [r for r in reviews.review_id if r in labeled]
    if not done:
        print("nhan_A.xlsx chưa có nhãn nào. Gán nhãn theo gold/HUONG_DAN_GAN_NHAN.md rồi chạy lại.")
        return
    empty = [r for r in ids if r not in done]
    if empty:
        print(f"{len(empty)} review chưa có ô nào được gán (coi là 'không nhắc khía cạnh nào'): {empty[:5]}...")

    pred = predict(reviews[reviews.review_id.isin(ids)])
    res = G.score(gold_a, pred, ids)
    res["split"], res["lexicon_version"] = a.split, LEXICON_VERSION

    fb = gd / "nhan_B.xlsx"
    if fb.exists():
        gold_b = G.read_labels(fb)
        if len(gold_b):
            common = [r for r in G.labeled_ids(fb) if r in set(ids)]
            res["kappa"] = G.kappa(gold_a, gold_b, common)

    print(f"Tập {a.split}: {res['n_reviews']} review · {res['n_gold']} nhãn gold · {res['n_pred']} dự đoán "
          f"· luật {LEXICON_VERSION}")
    for name in ("detection", "pair"):
        m = res[name]
        label = "Phát hiện khía cạnh" if name == "detection" else "Bộ (khía cạnh, cảm xúc)"
        print(f"  {label:26s} P {m['P']:.3f}  R {m['R']:.3f}  F1 {m['F1']:.3f}  (tp {m['tp']}, fp {m['fp']}, fn {m['fn']})")
    print(f"  Macro-F1 cảm xúc trên {res['sentiment_n']} khía cạnh phát hiện đúng: {res['sentiment_macro_f1']:.3f}")
    if "kappa" in res:
        k = res["kappa"]
        print(f"  Kappa ({k['n_reviews']} review chung): phát hiện {k['kappa_detection']:.3f}, "
              f"nhãn đầy đủ {k['kappa_label']:.3f}, đồng ý {k['agreement']:.1%}")
    print("\n  Theo khía cạnh:")
    for asp, m in res["per_aspect"].items():
        print(f"    {ASPECTS[asp]:24s} P {m['P']:.2f}  R {m['R']:.2f}  F1 {m['F1']:.2f}  (gold {m['tp'] + m['fn']})")

    (gd / f"ket_qua_{a.split}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    g = {(r, x): p for r, x, p in zip(gold_a.review_id, gold_a.aspect, gold_a.polarity, strict=True) if r in set(ids)}
    p = {(r, x): (pol, ev) for r, x, pol, ev in zip(pred.review_id, pred.aspect, pred.polarity, pred.evidence,
                                                     strict=True)}
    text = dict(zip(reviews.review_id, reviews.title.fillna("") + " | " + reviews.text.fillna(""), strict=True))
    errs = []
    for k in sorted(g.keys() | p.keys()):
        gp, pp = g.get(k), p.get(k, (None, None))[0]
        if gp == pp:
            continue
        kind = "bỏ sót" if pp is None else "thừa" if gp is None else "sai cảm xúc"
        errs.append({"review_id": k[0], "aspect": k[1], "loai_loi": kind, "gold": gp, "may": pp,
                     "bang_chung_may": p.get(k, (None, ""))[1], "review": text.get(k[0], "")[:400],
                     "nhom_loi": ""})
    pd.DataFrame(errs).to_csv(gd / f"loi_{a.split}.csv", index=False, encoding="utf-8-sig")
    print(f"\nĐã ghi {len(errs)} lỗi vào {gd / f'loi_{a.split}.csv'} (điền cột nhom_loi khi phân tích lỗi).")


if __name__ == "__main__":
    main()
