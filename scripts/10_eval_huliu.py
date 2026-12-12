"""Chấm Opinion Mining trên tập gold phụ của Hu & Liu (Nokia 6610), mục 4.4 của đề xuất.

Nhãn gốc dạng "feature[+2]" gắn với từng câu. Ánh xạ feature -> khía cạnh theo resources/huliu_feature_map.csv,
rồi gộp ở mức review: cực = dấu của tổng điểm các nhãn cùng khía cạnh. Hu & Liu chỉ gán nhãn đặc trưng có ý kiến,
nên chỉ so các khía cạnh mang cảm xúc (bỏ trung tính ở cả hai phía) và chỉ trên khía cạnh có ít nhất một nhãn
ánh xạ được.

Dùng: python scripts/10_eval_huliu.py "data/raw/huliu/customer review data/Nokia 6610.txt"
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aspectrec import gold as G  # noqa: E402
from aspectrec import opinion  # noqa: E402
from aspectrec.aspects import ASPECTS, LEXICON_VERSION  # noqa: E402

TAG = re.compile(r"([^,\[\]]+?)\s*\[([+-])(\d)\]((?:\[[a-z]+\])*)")


def parse(path: Path):
    reviews, cur = [], None
    for line in path.read_text(encoding="latin-1").splitlines():
        if line.startswith("*"):
            continue
        if line.startswith("[t]"):
            cur = {"title": line[3:].strip(), "sentences": [], "labels": []}
            reviews.append(cur)
            continue
        if "##" not in line or cur is None:
            continue
        tags, sent = line.split("##", 1)
        cur["sentences"].append(sent.strip())
        for f, sign, n, _ in TAG.findall(tags):
            cur["labels"].append((f.strip().lower(), (1 if sign == "+" else -1) * int(n)))
    return reviews


def main():
    path = Path(sys.argv[1])
    fmap = pd.read_csv(ROOT / "resources" / "huliu_feature_map.csv").set_index("feature").aspect.to_dict()
    reviews = parse(path)
    gold_rows, pred_rows, unmapped, n_labels, n_mapped = [], [], Counter(), 0, 0
    lex = opinion.load_lexicon()
    for i, r in enumerate(reviews):
        rid = f"N{i:03d}"
        agg = defaultdict(int)
        for f, s in r["labels"]:
            n_labels += 1
            a = fmap.get(f)
            if a is None:
                unmapped[f] += 1
            if a and a != "none":
                n_mapped += 1
                agg[a] += s
        for a, s in agg.items():
            gold_rows.append((rid, a, "positive" if s > 0 else "negative" if s < 0 else "neutral"))
        doc = r["title"] + ".\n" + "\n".join(r["sentences"])
        for o in opinion.analyze(doc, lex).opinions:
            pred_rows.append((rid, o.aspect, o.polarity))
    gold = pd.DataFrame(gold_rows, columns=["review_id", "aspect", "polarity"])
    pred = pd.DataFrame(pred_rows, columns=["review_id", "aspect", "polarity"])
    ids = [f"N{i:03d}" for i in range(len(reviews))]
    asp = sorted(set(gold.aspect))  # chỉ chấm khía cạnh có nhãn ánh xạ được
    res = G.score(gold, pred, ids, aspects=asp, polar_only=True)
    res.update({"lexicon_version": LEXICON_VERSION, "n_labels": n_labels, "n_mapped": n_mapped,
                "mapped_rate": n_mapped / n_labels, "aspects_scored": asp,
                "unmapped_features_not_in_map": dict(unmapped)})

    print(f"Nokia 6610: {len(reviews)} review, {n_labels} nhãn; ánh xạ được {n_mapped} nhãn ({n_mapped / n_labels:.0%}) "
          f"về {len(asp)} khía cạnh: {', '.join(ASPECTS[a] for a in asp)}")
    if unmapped:
        print("  Feature chưa có trong bảng ánh xạ:", dict(unmapped))
    for name, label in (("detection", "Phát hiện (khía cạnh có ý kiến)"), ("pair", "Bộ (khía cạnh, cảm xúc)")):
        m = res[name]
        print(f"  {label:32s} P {m['P']:.3f}  R {m['R']:.3f}  F1 {m['F1']:.3f}  (tp {m['tp']}, fp {m['fp']}, fn {m['fn']})")
    print(f"  Macro-F1 cảm xúc (2 lớp) trên {res['sentiment_n']} khía cạnh phát hiện đúng: {res['sentiment_macro_f1']:.3f}")
    for a, m in res["per_aspect"].items():
        print(f"    {ASPECTS[a]:24s} P {m['P']:.2f}  R {m['R']:.2f}  F1 {m['F1']:.2f}  (gold {m['tp'] + m['fn']})")
    out = ROOT / "gold" / "ket_qua_huliu_nokia.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
