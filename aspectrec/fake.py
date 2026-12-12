"""Sinh bộ artifact GIẢ nhưng đúng schema, để làm demo và CI trước khi có kết quả thật.

Không dùng dữ liệu Amazon. Review giả được ghép từ mẫu câu rồi chạy qua đúng `opinion.analyze`,
hồ sơ dựng bằng `profiles`, điểm kết hợp bằng `fusion`, chỉ số bằng `metrics`. Nhờ vậy chạy hàm này
cũng là một bài test đầu–cuối cho toàn bộ khung.

Dùng:  python -m aspectrec.fake <thư_mục_ra> [--seed 0] [--fmt csv|parquet]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import fusion, metrics, opinion, profiles, schema
from .aspects import ASPECT_KEYS, KEYWORDS

TRAIN_START, TRAIN_END = pd.Timestamp("2021-10-01"), pd.Timestamp("2023-01-21")
PARAMS = {"beta": 0.3, "gamma": 0.5, "lambda": 0.3, "k": 3}
CONFIGS = {  # trọng số từng thành phần (mục 7.3); PPR0 = PPR với λ = 0
    "A": {"lightgcn": 1},
    "B": {"lightgcn": 1, "ppr0": PARAMS["beta"]},
    "C": {"lightgcn": 1, "ppr": PARAMS["beta"]},
    "D": {"lightgcn": 1, "aspect": PARAMS["gamma"]},
    "D'": {"lightgcn": 1, "quality": PARAMS["gamma"]},
    "E": {"lightgcn": 1, "ppr": PARAMS["beta"], "aspect": PARAMS["gamma"]},
}
BRANDS = ["Nova", "Arc", "Lumo", "Kite", "Zenda", "Orbi", "Pexa", "Volt"]
PRODUCTS = ["USB-C Cable 2m", "Slim Phone Case", "Power Bank 10000mAh", "Tempered Glass Screen Protector",
            "Wireless Charger Pad", "Car Vent Mount", "Bluetooth Earbuds", "Smartphone 128GB", "Ring Light Tripod"]
POS = ["great", "excellent", "amazing", "solid", "perfect", "good"]
NEG = ["terrible", "poor", "awful", "disappointing", "bad", "weak"]
TEMPLATES = {
    1: ["The {kw} is {pos}.", "Really {pos} {kw}, very happy.", "I love the {kw}.", "The {kw} is not bad at all."],
    -1: ["The {kw} is {neg}.", "Honestly the {kw} is {neg}", "The {kw} is not good.", "I hate the {kw}."],
    0: ["It has a {kw}.", "I checked the {kw} first."],
}


def _sentence(rng, aspect: str, pol: int) -> str:
    kw = str(rng.choice(KEYWORDS[aspect][:4]))
    t = str(rng.choice(TEMPLATES[pol]))
    return t.format(kw=kw, pos=rng.choice(POS), neg=rng.choice(NEG))


def make(n_users: int = 40, n_items: int = 300, seed: int = 0) -> tuple[dict[str, pd.DataFrame], dict]:
    rng = np.random.default_rng(seed)
    n_asp = len(ASPECT_KEYS)

    # Sản phẩm: ~85% thưa (1–5 tương tác train), còn lại dày; chất lượng ẩn theo khía cạnh
    dense = rng.random(n_items) < 0.15
    n_train = np.where(dense, rng.integers(6, 60, n_items), rng.integers(1, 6, n_items))
    item_ids = [f"FAKE{i:05d}" for i in range(n_items)]
    titles = [f"{rng.choice(BRANDS)} {rng.choice(PRODUCTS)}" for _ in range(n_items)]
    quality = rng.choice([-1, 0, 1], size=(n_items, n_asp), p=[0.25, 0.35, 0.4])
    item_emb = rng.normal(size=(n_items, 8))

    # Người dùng: mỗi người quan tâm 2–3 khía cạnh
    user_ids = [f"U{u:04d}" for u in range(n_users)]
    fav = [rng.choice(n_asp, size=rng.integers(2, 4), replace=False) for _ in range(n_users)]
    user_emb = rng.normal(size=(n_users, 8))

    # Review train: người dùng demo + người dùng khác cho đủ n_train của từng sản phẩm
    popularity = n_train / n_train.sum()
    reviews, hist_pairs = [], set()
    span = (TRAIN_END - TRAIN_START).total_seconds()

    def add_review(uid, i, asp_pref):
        aspects_here = rng.choice(asp_pref, size=min(2, len(asp_pref)), replace=False)
        text = " ".join(_sentence(rng, ASPECT_KEYS[a], int(quality[i, a]) if rng.random() < 0.8 else 0)
                        for a in aspects_here)
        ts = TRAIN_START + pd.Timedelta(seconds=float(rng.random() * span) - 1)
        rating = int(np.clip(4 + quality[i, aspects_here].sum(), 1, 5))
        reviews.append((f"R{len(reviews):06d}", uid, item_ids[i], ts, rating, text))

    for u, uid in enumerate(user_ids):
        for i in rng.choice(n_items, size=rng.integers(5, 13), replace=False, p=popularity):
            hist_pairs.add((u, int(i)))
            add_review(uid, int(i), np.concatenate([fav[u], rng.choice(n_asp, 1)]))
    have = np.bincount([i for _, i in hist_pairs], minlength=n_items)
    for i in range(n_items):
        for _ in range(max(0, int(n_train[i]) - int(have[i]))):
            add_review(f"X{rng.integers(1e6):06d}", i, np.arange(n_asp))
    n_train = np.maximum(n_train, have)
    rv = pd.DataFrame(reviews, columns=["review_id", "user_id", "item_id", "timestamp", "rating", "text"])

    # Opinion Mining thật trên review giả
    lex = opinion.load_lexicon()
    ra_rows = [
        (r.review_id, r.user_id, r.item_id, r.timestamp, o.aspect, o.polarity, o.score, o.evidence)
        for r in rv.itertuples(index=False) for o in opinion.analyze(r.text, lex).opinions
    ]
    ra = pd.DataFrame(ra_rows, columns=list(schema.TABLES["review_aspects"]))

    up = profiles.user_profile(ra, rv.groupby("user_id").size())
    ip = profiles.item_profile(ra, k=PARAMS["k"])
    W = profiles.to_matrix(up, "user_id", "w", user_ids)
    S = profiles.to_matrix(ip, "item_id", "s", item_ids)
    Q = profiles.quality_prior(ip).reindex(item_ids).fillna(0).to_numpy()

    # Điểm thành phần giả: LightGCN thiên về sản phẩm phổ biến; PPR = LightGCN + nhiễu (+ đường qua khía cạnh)
    log_pop = np.log1p(n_train)
    comp = {
        "lightgcn": user_emb @ item_emb.T * 0.5 + log_pop,
        "ppr0": user_emb @ item_emb.T * 0.3 + 1.2 * log_pop + rng.normal(0, 0.5, (n_users, n_items)),
    }
    comp["ppr"] = comp["ppr0"] + PARAMS["lambda"] * 3 * (W @ np.clip(S, 0, None).T)
    comp["aspect"] = profiles.aspect_match(W, S)
    comp["quality"] = np.tile(Q, (n_users, 1))

    exclude = [set() for _ in user_ids]
    for u, i in hist_pairs:
        exclude[u].add(i)
    rec_rows, ranked_all = [], {}
    col = {"lightgcn": "c_lightgcn", "ppr": "c_ppr", "ppr0": "c_ppr", "aspect": "c_aspect", "quality": "c_quality"}
    for model, weights in CONFIGS.items():
        total, contrib = fusion.fuse(comp, weights)
        top = fusion.top_k(total, 100, exclude)
        ranked_all[model] = {user_ids[u]: [item_ids[i] for i in top[u]] for u in range(n_users)}
        for u in range(n_users):
            for r, i in enumerate(top[u][:10]):
                row = {"model": model, "user_id": user_ids[u], "rank": r + 1, "item_id": item_ids[i],
                       "score": float(total[u, i])}
                row.update({col[n]: float(c[u, i]) for n, c in contrib.items()})
                rec_rows.append(row)
    pop_top = fusion.top_k(np.tile(n_train.astype(float), (n_users, 1)), 100, exclude)
    ranked_all["POP"] = {user_ids[u]: [item_ids[i] for i in pop_top[u]] for u in range(n_users)}
    for u in range(n_users):
        for r, i in enumerate(pop_top[u][:10]):
            rec_rows.append({"model": "POP", "user_id": user_ids[u], "rank": r + 1, "item_id": item_ids[i],
                             "score": float(n_train[i])})
    recs = pd.DataFrame(rec_rows)
    for c in schema.CONTRIB_COLS:
        if c not in recs:
            recs[c] = np.nan

    # Tập test giả để có bảng chỉ số: mỗi người 1–3 sản phẩm chưa mua, nghiêng về sản phẩm hợp sở thích
    affinity = fusion.zscore_rows(comp["lightgcn"]) + fusion.zscore_rows(comp["aspect"])
    truth = []
    for u in range(n_users):
        cand = [i for i in np.argsort(-affinity[u])[:60] if i not in exclude[u]]
        for i in rng.choice(cand, size=rng.integers(1, 4), replace=False):
            truth.append((user_ids[u], item_ids[i]))
    truth_df = pd.DataFrame(truth, columns=["user_id", "item_id"])
    group = dict(zip(item_ids, np.where(n_train <= 5, "sparse", "dense"), strict=False))
    mrows = []
    for model, ranked in ranked_all.items():
        m = metrics.by_group(ranked, truth_df, group)
        m.insert(0, "model", model)
        mrows.append(m)
    met = pd.concat(mrows, ignore_index=True)
    met["ci_low"], met["ci_high"] = np.nan, np.nan

    users = pd.DataFrame({"user_id": user_ids, "n_train": [len(e) for e in exclude]})
    items = pd.DataFrame({"item_id": item_ids, "title": titles, "n_train": n_train,
                          "group": np.where(n_train <= 5, "sparse", "dense")})
    history = rv[rv.user_id.isin(user_ids)][["user_id", "item_id", "timestamp", "rating"]]
    tables = {
        "users": users, "items": items, "history": history.reset_index(drop=True), "review_aspects": ra,
        "user_profile": up[up.user_id.isin(user_ids)].reset_index(drop=True),  # idf vẫn tính trên mọi người dùng
        "item_profile": ip, "recs": recs, "metrics": met,
    }
    meta = {
        "is_fake": True, "seed": seed, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_end": str(TRAIN_END.date()), "params": PARAMS, "source": "aspectrec.fake",
        "note": "Dữ liệu GIẢ để dựng demo và CI. Không dùng số liệu này trong báo cáo.",
    }
    return tables, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--users", type=int, default=40)
    ap.add_argument("--items", type=int, default=300)
    ap.add_argument("--fmt", choices=["csv", "parquet"], default="csv")
    a = ap.parse_args(argv)
    tables, meta = make(a.users, a.items, a.seed)
    out = schema.save(tables, meta, a.out, a.fmt)
    print(f"Đã ghi artifact giả vào {out}: " + ", ".join(f"{k}={len(v)}" for k, v in tables.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
