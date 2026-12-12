"""Chạy Opinion Mining (luật bản 2, `aspectrec.opinion`) trên toàn bộ review train và đo lại các con số của đề xuất.

Đầu vào:  <split_dir>/reviews_sample.pkl, interactions_{train,val}.pkl   (từ scripts 02–03)
Đầu ra:   <split_dir>/opinion/
  review_aspects.pkl        mỗi dòng = review × khía cạnh (mục 4.1, 4.3 Bước 6)
  user_profile.pkl          w_u(a) (mục 5.1)
  item_profile_k1.pkl, item_profile_k3.pkl   s_i(a) với k = 1 và 3 (mục 5.2)
  stats.json                độ phủ, phân bố cảm xúc, hồ sơ, AUC (so với bản regex trong docs/BAO_CAO_KHA_THI_DU_LIEU.md)
  examples.txt              60 ví dụ ngẫu nhiên để soi tay
  feature_candidates.csv    ~300 cụm danh từ phổ biến để gán tay vào 8 khía cạnh (mục 4.3 Bước 2)

Chỉ đọc review train (chống rò rỉ, mục 3.5).
Dùng: python scripts/07_opinion_mining.py data/w18_all_end0331 [--workers 8] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aspectrec import opinion, profiles  # noqa: E402
from aspectrec.aspects import ASPECT_KEYS, KEYWORDS, LEXICON_VERSION  # noqa: E402

# ---------------------------------------------------------------- ứng viên đặc trưng kiểu Hu & Liu
# Không có POS tagger trên máy, nên lấy "danh từ" bằng mẫu: từ hạn định + 1–2 từ không phải từ dừng / từ cảm xúc.
DETERMINERS = {"the", "this", "my", "its", "these", "those", "their", "your", "his", "her", "our"}
STOP = set("""
a an and or but if then than so as at by for from in into of off on onto out over to up with without about after
again against all am are be been being before below between both can could did do does doing down during each few
further had has have having he her here hers herself him himself his how i is it it's its itself just me more most
my myself no nor not now once only other our ours ourselves own same she should some such that the their theirs them
themselves there these they this those through too under until very was we were what when where which while who whom
why will would you your yours yourself yourselves one two three get got also really even still much many lot lots
any every way thing things time times something anything nothing first last new old other another same back well
use used using make made way since because like just ever again around while however though although yet
""".split())
KNOWN = {w for kws in KEYWORDS.values() for kw in kws for w in kw.split()}


def candidates(toks: list[str], pol: dict) -> set[str]:
    out = set()
    for p, t in enumerate(toks[:-1]):
        if t not in DETERMINERS:
            continue
        a = toks[p + 1]
        if len(a) < 3 or not a.isalpha() or a in STOP or a in pol:
            continue
        out.add(a)
        if p + 2 < len(toks):
            b = toks[p + 2]
            if len(b) >= 3 and b.isalpha() and b not in STOP and b not in pol:
                out.add(f"{a} {b}")
    return out


# ---------------------------------------------------------------- worker
def work(chunk: list[tuple]) -> tuple[list, Counter, Counter, dict, int]:
    pol = opinion.load_lexicon()
    rows, kw_hits, cand_df, cand_ex, n_skip = [], Counter(), Counter(), {}, 0
    for rid, uid, iid, ts, title, text in chunk:
        doc = f"{title}.\n{text}" if title else text
        res = opinion.analyze(doc, pol)
        n_skip += any(c.skipped for c in res.clauses)
        kw_hits.update(m.keyword for m in res.mentions)
        for o in res.opinions:
            rows.append((rid, uid, iid, ts, o.aspect, o.polarity, o.score, o.n_mentions, o.evidence))
        for c in res.clauses:
            if c.skipped:
                continue
            for cand in candidates(opinion.tokenize(c.text), pol):
                cand_df[cand] += 1
                if cand not in cand_ex and len(c.text) < 160:
                    cand_ex[cand] = c.text
    return rows, kw_hits, cand_df, cand_ex, n_skip


def auc(a: np.ndarray, b: np.ndarray) -> float:
    return float((a > b).mean() + 0.5 * (a == b).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N review đầu (thử nhanh)")
    ap.add_argument("--n-candidates", type=int, default=300)
    args = ap.parse_args()
    sd = Path(args.split_dir)
    out = sd / "opinion"
    out.mkdir(exist_ok=True)
    t0 = time.time()

    rv = pd.read_pickle(sd / "reviews_sample.pkl")
    rv = rv[rv.split == "train"].reset_index(drop=True)  # chống rò rỉ: chỉ review train
    if args.limit:
        rv = rv.head(args.limit)
    rv["review_id"] = "R" + rv.index.astype(str).str.zfill(6)
    rv["ts"] = pd.to_datetime(rv.timestamp, unit="ms")
    recs = list(zip(rv.review_id, rv.user_id, rv.parent_asin, rv.ts, rv.title.fillna(""), rv.text.fillna(""),
                    strict=True))
    step = 2000
    chunks = [recs[i:i + step] for i in range(0, len(recs), step)]
    print(f"Review train: {len(rv):,} · {len(chunks)} lô · {args.workers} tiến trình", flush=True)

    rows, kw_hits, cand_df, cand_ex, n_skip = [], Counter(), Counter(), {}, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (r, kh, cd, ce, sk) in enumerate(ex.map(work, chunks), 1):
            rows += r
            kw_hits.update(kh)
            cand_df.update(cd)
            for c, e in ce.items():
                cand_ex.setdefault(c, e)
            n_skip += sk
            if k % 20 == 0 or k == len(chunks):
                print(f"  {k}/{len(chunks)} lô · {time.time() - t0:.0f}s", flush=True)

    ra = pd.DataFrame(rows, columns=["review_id", "user_id", "item_id", "timestamp", "aspect", "polarity", "score",
                                     "n_mentions", "evidence"])
    ra.to_pickle(out / "review_aspects.pkl")
    n = len(rv)

    # ------------------------------------------------ mức review
    has_any = ra.review_id.nunique() / n
    has_polar = ra[ra.polarity != "neutral"].review_id.nunique() / n
    per_aspect = {}
    for a in ASPECT_KEYS:
        s = ra[ra.aspect == a].polarity
        per_aspect[a] = {"pct_reviews": len(s) / n, "pos": float((s == "positive").mean()),
                         "neg": float((s == "negative").mean()), "neu": float((s == "neutral").mean())}

    # ------------------------------------------------ hồ sơ
    n_rev_user = rv.groupby("user_id").size()
    up = profiles.user_profile(ra, n_rev_user)
    up.to_pickle(out / "user_profile.pkl")
    tr = pd.read_pickle(sd / "interactions_train.pkl")
    val = pd.read_pickle(sd / "interactions_val.pkl")
    cnt = tr.groupby("parent_asin").size()
    vw = val[val.user_id.isin(set(tr.user_id))].copy()
    vw["cnt"] = vw.parent_asin.map(cnt).fillna(0)
    users = pd.Index(sorted(set(up.user_id) | set(vw.user_id)))
    W = profiles.to_matrix(up, "user_id", "w", users)
    upos = pd.Series(np.arange(len(users)), index=users)

    rng = np.random.default_rng(0)
    groups = {"sparse": (cnt <= 5, (vw.cnt >= 1) & (vw.cnt <= 5)), "dense": (cnt > 5, vw.cnt > 5)}
    negs = {g: rng.choice(cnt[pm].index.to_numpy(), size=int(vm.sum())) for g, (pm, vm) in groups.items()}
    prof_stats, signal = {}, {}
    for k in (1, 3):
        ip = profiles.item_profile(ra, k=k)
        ip.to_pickle(out / f"item_profile_k{k}.pkl")
        items = cnt.index
        S = profiles.to_matrix(ip, "item_id", "s", items)
        ipos = pd.Series(np.arange(len(items)), index=items)
        Q = S.mean(axis=1)
        for g, (pm, vm) in groups.items():
            pool = cnt[pm].index
            Sg = S[ipos[pool].to_numpy()]
            prof_stats[f"k{k}_{g}"] = {
                "n_items": len(pool),
                "has_profile": float(pool.isin(ip.item_id.unique()).mean()),
                "has_nonzero_s": float((np.abs(Sg) > 0).any(axis=1).mean()),
                "mean_max_abs_s": float(np.abs(Sg).max(axis=1).mean()),
            }
            sub = vw[vm]
            u = upos[sub.user_id].to_numpy()
            ip_pos, in_neg = ipos[sub.parent_asin].to_numpy(), ipos[negs[g]].to_numpy()
            sp = (W[u] * S[ip_pos]).sum(axis=1)
            sn = (W[u] * S[in_neg]).sum(axis=1)
            signal[f"k{k}_{g}"] = {
                "n_pairs": len(sub), "s_aspect_nonzero": float((sp != 0).mean()), "s_aspect_pos": float((sp > 0).mean()),
                "auc_s_aspect": auc(sp, sn), "auc_quality_Q": auc(Q[ip_pos], Q[in_neg]),
            }
    val_users = vw.drop_duplicates("user_id").user_id
    stats = {
        "n_train_reviews": n, "seconds": round(time.time() - t0, 1), "lexicon_version": LEXICON_VERSION,
        "review_has_aspect": has_any, "review_has_polar_aspect": has_polar,
        "aspects_per_review_with_aspect": float(ra.groupby("review_id").size().mean()),
        "reviews_with_skipped_shipping_clause": n_skip / n,
        "per_aspect": per_aspect,
        "top_keywords": kw_hits.most_common(30),
        "val_users_with_profile": float(val_users.isin(set(up.user_id)).mean()),
        "profiles": prof_stats, "signal_val": signal,
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------ ví dụ soi tay + ứng viên đặc trưng
    random.seed(0)
    with open(out / "examples.txt", "w", encoding="utf-8") as f:
        for r in ra.sample(min(60, len(ra)), random_state=0).itertuples(index=False):
            f.write(f"[{r.aspect} | {r.polarity} | {r.score:+.2f}] {r.evidence[:220]}\n")
    cand = pd.DataFrame([(c, d, cand_ex.get(c, "")) for c, d in cand_df.most_common()],
                        columns=["phrase", "n_reviews", "example"])
    cand["already_keyword"] = cand.phrase.map(lambda p: any(w in KNOWN for w in p.split()))
    cand = cand[cand.n_reviews >= 20]
    top = pd.concat([cand[~cand.already_keyword].head(args.n_candidates), cand[cand.already_keyword].head(50)])
    top["aspect"] = ""  # người gán điền: battery/camera/display/performance/price/design/durability/fit/skip
    top.to_csv(out / "feature_candidates.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------ báo cáo
    print(f"\nXong sau {time.time() - t0:.0f}s. Kết quả trong {out}")
    print(f"Review có >= 1 khía cạnh: {has_any:.1%} · có >= 1 khía cạnh mang cảm xúc: {has_polar:.1%} · "
          f"bỏ mệnh đề giao hàng ở {n_skip / n:.1%} review")
    print(pd.DataFrame(per_aspect).T.round(3).to_string())
    print("Từ khóa khớp nhiều nhất:", ", ".join(f"{k}({v})" for k, v in kw_hits.most_common(20)))
    print(f"Người dùng val có hồ sơ: {stats['val_users_with_profile']:.1%}")
    print(pd.DataFrame(prof_stats).T.round(3).to_string())
    print(pd.DataFrame(signal).T.round(3).to_string())


if __name__ == "__main__":
    main()
