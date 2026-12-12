"""Ước lượng nhanh độ phủ của Opinion Mining dựa trên từ điển (mục 4–5 của đề xuất).

Bản xấp xỉ, KHÔNG phải pipeline cuối: chỉ dùng từ khóa gốc trong bảng 4.2 (chưa mở rộng bằng danh từ phổ biến),
tách từ bằng regex thay cho spaCy, so khớp dạng số nhiều đơn giản thay cho lemma. Mục đích: biết độ phủ hồ sơ
khía cạnh của sản phẩm thưa có đủ để S_Aspect tác động hay không.

Dùng: python 04_aspect_coverage.py <split_dir> <lexicon_dir>
"""
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sd, lexd = Path(sys.argv[1]), Path(sys.argv[2])  # thêm --no-case để bỏ từ khóa "case"

ASPECTS = {
    "Battery": "battery batteries charge charging lasts power mah",
    "Camera": "camera photo picture lens video selfie",
    "Display": "screen display brightness resolution touch",
    "Performance": "speed fast slow lag performance processor app",
    "Price/Value": "price value money cost cheap worth expensive",
    "Design": "design look color size weight feel slim",
    "Durability": "durable sturdy quality broke cracked scratch lasted",
    "Compatibility/Fit": "fit fits compatible port cable connect" + ("" if "--no-case" in sys.argv else " case"),
}
KW = {w: a for a, ws in ASPECTS.items() for w in ws.split()}
DOMAIN = {"lasts": 1, "snug": 1, "drains": -1, "died": -1, "cracked": -1, "loose": -1}


def load(p):
    return {l.strip() for l in p.read_text(encoding="latin-1").splitlines() if l.strip() and not l.startswith(";")}


POL = {w: 1 for w in load(lexd / "positive-words.txt")}
POL.update({w: -1 for w in load(lexd / "negative-words.txt")})
POL.update(DOMAIN)
NEG = {"not", "no", "never", "hardly", "barely", "without", "dont", "doesnt", "didnt", "isnt", "wasnt", "cant", "wont"}
TOK = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)*")
CLAUSE = re.compile(r"[.!?;\n]+|\b(?:but|however|although|though)\b")


def aspect_of(tok):
    if tok in KW:
        return KW[tok]
    if tok.endswith("s") and tok[:-1] in KW:
        return KW[tok[:-1]]
    return None


def mine(text):
    """Trả về {aspect: (score, n_mentions, evidence)} và danh sách từ khóa đã khớp."""
    res, hits = {}, []
    for clause in CLAUSE.split(text.lower()):
        toks = [t.replace("’", "'") for t in TOK.findall(clause)]
        for p, t in enumerate(toks):
            a = aspect_of(t)
            if not a:
                continue
            hits.append(t)
            sc = 0.0
            for q in range(max(0, p - 5), min(len(toks), p + 6)):
                if q == p or toks[q] not in POL:
                    continue
                s = POL[toks[q]]
                if any(x in NEG or x.endswith("n't") for x in toks[max(0, q - 3):q]):
                    s = -s
                sc += s / abs(p - q)
            old = res.get(a, (0.0, 0, "", 0.0))
            ev = clause.strip() if abs(sc) >= old[3] else old[2]
            res[a] = (old[0] + sc, old[1] + 1, ev, max(old[3], abs(sc)))
    return {a: v[:3] for a, v in res.items()}, hits


rv = pd.read_pickle(sd / "reviews_sample.pkl")
train = rv[rv.split == "train"].copy()
val = pd.read_pickle(sd / "interactions_val.pkl")
print(f"Review train trong mẫu: {len(train):,}")

kw_hits, rows = Counter(), []
for r in train.itertuples(index=False):
    res, hits = mine(f"{r.title}. {r.text}")
    kw_hits.update(hits)
    for a, (sc, n, ev) in res.items():
        rows.append((r.user_id, r.parent_asin, a, sc, n, ev))
ra = pd.DataFrame(rows, columns=["user_id", "parent_asin", "aspect", "score", "n", "evidence"])
ra["polarity"] = np.sign(ra.score).astype(int)
train["key"] = train.user_id + "|" + train.parent_asin
ra_keys = set(ra.user_id + "|" + ra.parent_asin)
polar_keys = set((ra[ra.polarity != 0].user_id + "|" + ra[ra.polarity != 0].parent_asin))

print("\n=== Mức review ===")
print(f"Review có >= 1 khía cạnh: {train.key.isin(ra_keys).mean():.1%}; có >= 1 khía cạnh mang cảm xúc: "
      f"{train.key.isin(polar_keys).mean():.1%}; số khía cạnh TB/review có nhắc: "
      f"{ra.groupby(['user_id', 'parent_asin']).size().mean():.2f}")
tab = ra.groupby("aspect").agg(reviews=("n", "size"), pos=("polarity", lambda s: (s > 0).mean()),
                               neg=("polarity", lambda s: (s < 0).mean()), neu=("polarity", lambda s: (s == 0).mean()))
tab["% review"] = tab.reviews / len(train)
print(tab.sort_values("reviews", ascending=False).round(3).to_string())
print("\nTừ khóa khớp nhiều nhất:", ", ".join(f"{k}({v})" for k, v in kw_hits.most_common(25)))
print("Tỷ lệ lượt khớp từ 'case':", f"{kw_hits['case'] / max(1, sum(kw_hits.values())):.1%}")

# ---------- Hồ sơ ----------
print("\n=== Hồ sơ người dùng và sản phẩm (dựng trên train) ===")
users_prof = set(ra.user_id)
ic = train.groupby("parent_asin").size()
cnt = pd.read_pickle(sd / "interactions_train.pkl").groupby("parent_asin").size()
agg = ra.groupby(["parent_asin", "aspect"]).polarity.agg(
    pos=lambda s: (s > 0).sum(), neg=lambda s: (s < 0).sum(), neu=lambda s: (s == 0).sum()).reset_index()
agg["s"] = (agg.pos - agg.neg) / (agg.pos + agg.neg + agg.neu + 3)
item_any = set(agg.parent_asin)
item_nz = set(agg.loc[agg.s != 0, "parent_asin"])
for name, items in (("thưa 1–5", cnt[cnt <= 5].index), ("dày >5", cnt[cnt > 5].index)):
    print(f"Sản phẩm {name}: {len(items):,}; có hồ sơ: {pd.Index(items).isin(list(item_any)).mean():.1%}; "
          f"có ít nhất một s_i(a) != 0: {pd.Index(items).isin(list(item_nz)).mean():.1%}")
tr_users = set(pd.read_pickle(sd / "interactions_train.pkl").user_id)
vw = val[val.user_id.isin(tr_users)].copy()
vw["cnt"] = vw.parent_asin.map(cnt).fillna(0)
print(f"Người dùng có lịch sử trong val: {vw.user_id.nunique():,}; có hồ sơ khía cạnh: "
      f"{vw.drop_duplicates('user_id').user_id.isin(users_prof).mean():.1%}")

# S_Aspect != 0 cho cặp (u, i) đúng trong val
W = ra.groupby(["user_id", "aspect"]).size().unstack(fill_value=0)
nrev = train.groupby("user_id").size()
tf = W.div(nrev.reindex(W.index), axis=0)
idf = np.log(len(nrev) / (W > 0).sum())
w = tf * idf
w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
Smat = agg.pivot(index="parent_asin", columns="aspect", values="s").reindex(columns=w.columns).fillna(0)
for name, m in (("thưa 1–5", (vw.cnt >= 1) & (vw.cnt <= 5)), ("dày >5", vw.cnt > 5)):
    sub = vw[m]
    sc = [float(w.loc[u].values @ Smat.loc[i].values) if (u in w.index and i in Smat.index) else 0.0
          for u, i in zip(sub.user_id, sub.parent_asin)]
    sc = np.array(sc)
    print(f"Cặp val đúng, SP {name}: {len(sub):,}; S_Aspect != 0: {(sc != 0).mean():.1%}; S_Aspect > 0: {(sc > 0).mean():.1%}")

# ---------- Ví dụ để soi chất lượng ----------
random.seed(0)
ex = ra.sample(min(40, len(ra)), random_state=0)
with open(sd / "aspect_examples.txt", "w", encoding="utf-8") as f:
    for r in ex.itertuples(index=False):
        f.write(f"[{r.aspect} | {r.score:+.2f}] {r.evidence[:220]}\n")
print(f"\nĐã ghi 40 ví dụ ngẫu nhiên vào {sd / 'aspect_examples.txt'}")
