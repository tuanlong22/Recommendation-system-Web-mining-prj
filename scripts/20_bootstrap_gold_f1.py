"""Khoảng tin cậy bootstrap cho F1 của Opinion Mining trên hai tập gold (R05, thí nghiệm 2).

Lấy mẫu lại theo review 1000 lần (seed 2026), tính F1 phát hiện khía cạnh và F1 bộ
(khía cạnh, cảm xúc) trên tập test của mỗi tập gold, và hiệu F1 phát hiện giữa hai tập
(hai tập lấy mẫu độc lập). Không ghi gì vào thư mục gold.

  python scripts/20_bootstrap_gold_f1.py gold/g2 gold results/thi_nghiem_2/r05_gold_g2/bootstrap_f1.json
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aspectrec import gold as G  # noqa: E402
from aspectrec.aspects import LEXICON_VERSION  # noqa: E402

_spec = importlib.util.spec_from_file_location("eval_gold", ROOT / "scripts" / "09_eval_gold.py")
_ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ev)


def per_review(gold_dir: Path) -> np.ndarray:
    """Mỗi dòng: tp, fp, fn của phát hiện khía cạnh, rồi tp, fp, fn của bộ (khía cạnh, cảm xúc)."""
    rv = pd.read_csv(gold_dir / "gold_reviews.csv", dtype={"review_id": str})
    rv = rv[rv.split == "test"]
    labeled = set(G.labeled_ids(gold_dir / "nhan_A.xlsx"))
    ids = [r for r in rv.review_id if r in labeled]
    gold = G.read_labels(gold_dir / "nhan_A.xlsx")
    pred = _ev.predict(rv[rv.review_id.isin(ids)])
    rows = []
    for r in ids:
        g, p = gold[gold.review_id == r], pred[pred.review_id == r]
        ga, pa = set(g.aspect), set(p.aspect)
        gp, pp = set(zip(g.aspect, g.polarity, strict=True)), set(zip(p.aspect, p.polarity, strict=True))
        rows.append((len(ga & pa), len(pa - ga), len(ga - pa), len(gp & pp), len(pp - gp), len(gp - pp)))
    return np.array(rows)


def f1(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    return 2 * tp / (2 * tp + fp + fn)


def main() -> None:
    new_dir, old_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rng = np.random.default_rng(2026)
    res, det_boot = {}, {}
    for key, d in (("moi", new_dir), ("cu", old_dir)):
        a = per_review(d)
        s = a[rng.integers(0, len(a), size=(1000, len(a)))].sum(axis=1)
        det, pair = f1(s[:, :3]), f1(s[:, 3:])
        det_boot[key] = det
        tot = a.sum(axis=0)
        res[key] = {
            "gold_dir": str(d).replace("\\", "/"),
            "n_reviews": int(len(a)),
            "f1_detection": float(f1(tot[:3])),
            "f1_detection_ci95": [float(np.percentile(det, 2.5)), float(np.percentile(det, 97.5))],
            "f1_pair": float(f1(tot[3:])),
            "f1_pair_ci95": [float(np.percentile(pair, 2.5)), float(np.percentile(pair, 97.5))],
        }
    diff = det_boot["moi"] - det_boot["cu"]
    res["moi_tru_cu_f1_detection"] = {
        "diff": res["moi"]["f1_detection"] - res["cu"]["f1_detection"],
        "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
    }
    res["lexicon_version"] = LEXICON_VERSION
    res["note"] = "Bootstrap 1000 lần theo review, seed 2026; hai tập lấy mẫu độc lập."
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
