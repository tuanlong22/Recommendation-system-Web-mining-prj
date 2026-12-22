"""Điều phối Bước 3–6: thành phần điểm, lưới cấu hình A–E và D′, chọn tham số, test, bootstrap, xuất demo.

Notebook notebooks/aspectrec_pipeline.ipynb chỉ gọi các hàm ở đây. Mọi hàm chạy được trên CPU bằng numpy
(PPR dùng scipy hoặc torch nếu có), nên kiểm thử được trên máy không có GPU.

Score(u, i) = z(S_LightGCN) + β·z(S_PPR,λ) + γ·z(S_Aspect,k)       (mục 7.2)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from aspectrec import evaluate as E
from aspectrec import explain, metrics, schema, stageio
from aspectrec.cfdata import CFData
from aspectrec.graph import PPR, build_graph

GRID = {"beta": (0.1, 0.3, 0.5, 1.0), "gamma": (0.1, 0.3, 0.5, 1.0), "lam": (0.1, 0.3, 0.5), "k": (1, 3)}
CONFIGS = ("A", "B", "C", "D", "D'", "E")
REFS = ("PPR", "ASPECT", "QUALITY")
PAIRS = (("E", "A"), ("D", "D'"), ("C", "B"), ("B", "A"), ("D", "A"), ("D'", "A"))
REPORT_METRICS = ("ndcg@10", "recall@20", "recall@100", "median_best_rank", "hits@10")
USER_BOUNDS = (3, 5)  # nhóm người dùng theo số tương tác trong dữ liệu học: ≤ 3 | 4–5 | ≥ 6 (R07)
USER_GROUPS = ("≤3", "4–5", "≥6")


def ppr_key(lam: float) -> str:
    return f"ppr_l{lam:g}"


# ------------------------------------------------------------------ thành phần điểm
def load_embeddings(run_dir: str | Path, data: CFData) -> tuple[np.ndarray, np.ndarray]:
    d = Path(run_dir)
    users = (d / "users.txt").read_text(encoding="utf-8").split("\n")
    items = (d / "items.txt").read_text(encoding="utf-8").split("\n")
    if users != list(data.users) or items != list(data.items):
        raise ValueError(f"{d}: embedding không khớp dữ liệu học giai đoạn {data.stage} (sai thư mục run?)")
    return np.load(d / "emb_user.npy"), np.load(d / "emb_item.npy")


@dataclass
class Components:
    """Bản đồ tên -> score_fn(chỉ số người dùng) -> (B, n_items)."""

    data: CFData
    fns: dict

    def __getitem__(self, k):
        return self.fns[k]

    def __contains__(self, k):
        return k in self.fns

    def __iter__(self):
        return iter(self.fns)


def components(data: CFData, emb: tuple[np.ndarray, np.ndarray], asp: stageio.AspectInputs,
               lams=(0.0,) + GRID["lam"], ks=GRID["k"], alpha: float = 0.15, iters: int = 30,
               backend: str = "auto") -> Components:
    U, items_emb = (np.ascontiguousarray(x, dtype=np.float32) for x in emb)
    It = np.ascontiguousarray(items_emb.T)
    fns = {"lgcn": lambda ub: U[ub] @ It}
    for lam in lams:
        fns[ppr_key(lam)] = PPR(build_graph(data, asp.UA, asp.NPOS, lam), alpha, iters, backend)
    W = asp.W.astype(np.float32)
    for k in ks:
        St = np.ascontiguousarray(asp.S(k).astype(np.float32).T)
        q = asp.Q(k).astype(np.float32)
        fns[f"aspect_k{k:g}"] = (lambda St_: lambda ub: W[ub] @ St_)(St)
        fns[f"quality_k{k:g}"] = (lambda q_: lambda ub: np.broadcast_to(q_, (len(ub), len(q_))))(q)
    return Components(data, fns)


# ------------------------------------------------------------------ lưới cấu hình
def combo_table(grid: dict = GRID, refs: bool = True) -> pd.DataFrame:
    """Mỗi dòng một tổ hợp: config, beta, gamma, lam, k, weights (dict thành phần -> trọng số)."""
    rows = [("A", None, None, None, None, {"lgcn": 1.0})]
    for b in grid["beta"]:
        rows.append(("B", b, None, 0.0, None, {"lgcn": 1.0, ppr_key(0.0): b}))
        for lam in grid["lam"]:
            rows.append(("C", b, None, lam, None, {"lgcn": 1.0, ppr_key(lam): b}))
    for g in grid["gamma"]:
        for k in grid["k"]:
            rows.append(("D", None, g, None, k, {"lgcn": 1.0, f"aspect_k{k:g}": g}))
            rows.append(("D'", None, g, None, k, {"lgcn": 1.0, f"quality_k{k:g}": g}))
            for b in grid["beta"]:
                for lam in grid["lam"]:
                    rows.append(("E", b, g, lam, k, {"lgcn": 1.0, ppr_key(lam): b, f"aspect_k{k:g}": g}))
    if refs:  # từng thành phần đứng riêng, để phân tích
        for lam in (0.0,) + tuple(grid["lam"]):
            rows.append(("PPR", None, None, lam, None, {ppr_key(lam): 1.0}))
        for k in grid["k"]:
            rows.append(("ASPECT", None, None, None, k, {f"aspect_k{k:g}": 1.0}))
            rows.append(("QUALITY", None, None, None, k, {f"quality_k{k:g}": 1.0}))
    t = pd.DataFrame(rows, columns=["config", "beta", "gamma", "lam", "k", "weights"])
    t.insert(0, "combo", [_name(r) for r in t.itertuples()])
    return t


def _name(r) -> str:
    parts = [r.config] + [f"{p}{getattr(r, p):g}" for p in ("beta", "gamma", "lam", "k") if pd.notna(getattr(r, p))]
    return "|".join(parts)


def _wide(summary: pd.DataFrame) -> dict:
    out = {}
    for row in summary.to_dict("records"):
        for m in REPORT_METRICS:
            out[f"{m} {row['group']}"] = row[m]
    return out


def run_grid(data: CFData, comps: Components, table: pd.DataFrame, batch: int = 512, users=None,
             log=print) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Chấm mọi tổ hợp. Trả về (bảng một dòng/tổ hợp, {combo: bảng theo người dùng})."""
    ranked = E.grid(comps.fns, dict(zip(table.combo, table.weights, strict=True)), data, batch, users, log)
    rows, per_user = [], {}
    for r in table.itertuples(index=False):
        summ, pu = E.finish(ranked[r.combo], data)
        per_user[r.combo] = pu
        rows.append({"combo": r.combo, "config": r.config, "beta": r.beta, "gamma": r.gamma, "lam": r.lam,
                     "k": r.k, **_wide(summ)})
    return pd.DataFrame(rows), per_user


def select(results: pd.DataFrame, by: str = "ndcg@10 all") -> pd.DataFrame:
    """Tổ hợp tốt nhất của mỗi cấu hình theo cột `by` (mặc định NDCG@10 toàn bộ, mục 7.2)."""
    r = results.dropna(subset=[by])
    return r.loc[r.groupby("config")[by].idxmax()].set_index("config")


def chosen_weights(best: pd.DataFrame, table: pd.DataFrame) -> dict[str, dict]:
    w = dict(zip(table.combo, table.weights, strict=True))
    return {c: w[best.loc[c, "combo"]] for c in best.index}


def params_of(best: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for c, r in best.iterrows():
        out[c] = {p: (float(r[p]) if pd.notna(r[p]) else None) for p in ("beta", "gamma", "lam", "k")}
        out[c]["combo"] = r["combo"]
    return out


def user_groups(data: CFData, bounds=USER_BOUNDS) -> np.ndarray:
    """Nhãn nhóm của từng người dùng (theo chỉ số) theo số sản phẩm đã tương tác trong dữ liệu học."""
    n = np.diff(data.seen_indptr)
    return np.array(USER_GROUPS, dtype=object)[np.digitize(n, [bounds[0] + 0.5, bounds[1] + 0.5])]


def adaptive_beta(data: CFData, beta_by_group: dict[str, float], bounds=USER_BOUNDS) -> np.ndarray:
    """Mảng β theo chỉ số người dùng: mỗi người nhận β của nhóm mình (B-adapt, R07)."""
    missing = set(USER_GROUPS) - set(beta_by_group)
    if missing:
        raise ValueError(f"beta_by_group thiếu nhóm {sorted(missing)}")
    lut = {g: float(beta_by_group[g]) for g in USER_GROUPS}
    return np.array([lut[g] for g in user_groups(data, bounds)], dtype=np.float32)


def table_from_params(params: dict[str, dict], data: CFData | None = None) -> pd.DataFrame:
    """Dựng lại bảng tổ hợp từ tham số đã chọn (dùng ở giai đoạn test).

    Mỗi mục có thể ghi rõ "config" (A, B, C, D, D', E, PPR); không có thì lấy phần tên trước "@".
    "beta_by_group" ({nhóm: β}, kèm "bounds" nếu khác mặc định) cho β thích ứng theo nhóm người dùng; cần data.
    """
    rows = []
    for name, p in params.items():
        cfg = p.get("config") or name.split("@")[0]
        b, g, lam, k = (p.get(x) for x in ("beta", "gamma", "lam", "k"))
        w = {"lgcn": 1.0} if cfg in CONFIGS else {}
        if p.get("beta_by_group") is not None:
            if data is None:
                raise ValueError(f"{name}: β thích ứng cần data để biết nhóm của từng người dùng")
            w[ppr_key(lam)] = adaptive_beta(data, p["beta_by_group"], tuple(p.get("bounds", USER_BOUNDS)))
        elif b is not None:
            w[ppr_key(lam)] = b
        if g is not None:
            w[("quality_k" if cfg == "D'" else "aspect_k") + f"{k:g}"] = g
        if cfg == "PPR":
            w = {ppr_key(lam): 1.0}
        rows.append((name, cfg, b, g, lam, k, w))
    return pd.DataFrame(rows, columns=["combo", "config", "beta", "gamma", "lam", "k", "weights"])


# ------------------------------------------------------------------ bootstrap (mục 8.3)
def bootstrap(per_user: dict[str, pd.DataFrame], pairs=PAIRS, metric_names=("ndcg@10", "recall@100"),
              groups=("all", "sparse", "dense"), n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for x, y in pairs:
        if x not in per_user or y not in per_user:
            continue
        m = per_user[x].merge(per_user[y], on=["u", "group"], suffixes=("_x", "_y"))
        for g in groups:
            sub = m[m.group == g]
            if sub.empty:
                continue
            for met in metric_names:
                d = (sub[f"{met}_x"] - sub[f"{met}_y"]).to_numpy()
                mean, lo, hi = metrics.bootstrap_ci(d, n=n, seed=seed)
                rows.append({"so sánh": f"{x} − {y}", "group": g, "metric": met, "delta": mean, "ci_low": lo,
                             "ci_high": hi, "n_users": len(sub), "có ý nghĩa": bool(lo > 0 or hi < 0),
                             "hits@10 x": int(sub["hits@10_x"].sum()), "hits@10 y": int(sub["hits@10_y"].sum())})
    return pd.DataFrame(rows)


def bootstrap_did(per_user: dict[str, pd.DataFrame], quads, metric_names=("ndcg@10", "recall@100"),
                  groups=("all", "sparse", "dense"), n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Hiệu của hai hiệu theo người dùng, (x1 − y1) − (x2 − y2), bootstrap ghép cặp (thí nghiệm chéo backbone, R13).

    quads: các bộ (x1, y1, x2, y2). Chỉ dùng người dùng có mặt ở cả bốn mô hình trong cùng nhóm.
    """
    rows = []
    for quad in quads:
        if any(c not in per_user for c in quad):
            continue
        m = None
        for tag, c in zip(("x1", "y1", "x2", "y2"), quad, strict=True):
            d = per_user[c][["u", "group", *metric_names]].rename(columns={k: f"{k}_{tag}" for k in metric_names})
            m = d if m is None else m.merge(d, on=["u", "group"])
        x1, y1, x2, y2 = quad
        for g in groups:
            sub = m[m.group == g]
            if sub.empty:
                continue
            for met in metric_names:
                d1 = (sub[f"{met}_x1"] - sub[f"{met}_y1"]).to_numpy()
                d2 = (sub[f"{met}_x2"] - sub[f"{met}_y2"]).to_numpy()
                mean, lo, hi = metrics.bootstrap_ci(d1 - d2, n=n, seed=seed)
                rows.append({"so sánh": f"({x1} − {y1}) − ({x2} − {y2})", "group": g, "metric": met,
                             "hiệu 1": float(d1.mean()), "hiệu 2": float(d2.mean()), "delta": mean, "ci_low": lo,
                             "ci_high": hi, "n_users": len(sub), "có ý nghĩa": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def metrics_long(per_user: dict[str, pd.DataFrame], n: int = 1000, seed: int = 0,
                 metric_names=("recall@10", "recall@20", "recall@100", "ndcg@10")) -> pd.DataFrame:
    """Bảng metrics cho demo: trung bình và khoảng tin cậy bootstrap 95% của từng mô hình, nhóm, chỉ số."""
    rows = []
    for model, pu in per_user.items():
        for g, sub in pu.groupby("group"):
            for met in metric_names:
                mean, lo, hi = metrics.bootstrap_ci(sub[met].to_numpy(), n=n, seed=seed)
                rows.append({"model": model, "group": g, "metric": met, "value": mean, "ci_low": lo, "ci_high": hi,
                             "n_users": len(sub)})
            med = sub.best_rank.median()
            if pd.notna(med):  # nhóm unseen không có thứ hạng
                rows.append({"model": model, "group": g, "metric": "best_rank", "value": float(med),
                             "ci_low": np.nan, "ci_high": np.nan, "n_users": len(sub)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ xuất demo (mục 9)
def _topn(scores: np.ndarray, seen: list[np.ndarray], n: int) -> np.ndarray:
    s = np.array(scores, dtype=np.float64, copy=True, order="C")
    idx = np.arange(s.shape[1])
    out = np.empty((len(s), n), dtype=np.int64)
    for b in range(len(s)):
        s[b, seen[b]] = -np.inf
        out[b] = np.lexsort((idx, -s[b]))[:n]
    return out


def topk_overlap(fn_a, fn_b, data: CFData, users: np.ndarray, k: int = 20) -> float:
    """Tỷ lệ trùng trung bình giữa top-k của hai cách chấm (mục 6.2: PPR có bị kéo về Popularity không)."""
    seen = [data.seen(u) for u in users]
    ta, tb = _topn(np.asarray(fn_a(users)), seen, k), _topn(np.asarray(fn_b(users)), seen, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(ta, tb, strict=True)]))


def demo_users(data: CFData, n: int = 300, seed: int = 0) -> np.ndarray:
    """Nửa có đáp án thuộc nhóm thưa, nửa còn lại; cố định seed để demo ổn định."""
    rng = np.random.default_rng(seed)
    sparse_u = np.unique(data.truth.loc[data.truth.group == "sparse", "u"])
    other = np.setdiff1d(data.eval_users, sparse_u)
    a = rng.choice(sparse_u, size=min(n // 2, len(sparse_u)), replace=False)
    b = rng.choice(other, size=min(n - len(a), len(other)), replace=False)
    return np.sort(np.concatenate([a, b]))


CONTRIB = {"lgcn": "c_lightgcn", "ppr": "c_ppr", "aspect": "c_aspect", "quality": "c_quality"}


def demo_recs(data: CFData, comps: Components, weights: dict[str, dict], users: np.ndarray, n: int = 10,
              raw: dict | None = None) -> pd.DataFrame:
    """recs cho demo. weights: {mô hình: {thành phần: trọng số}} (đóng góp = trọng số · z);
    raw: {mô hình: score_fn} cho POP, BPR (điểm thô, không có cột đóng góp)."""
    seen = [data.seen(u) for u in users]
    need = sorted({c for w in weights.values() for c in w})
    z = {c: E.zscore_rows32(np.asarray(comps[c](users))) for c in need}
    rows = []
    for model, w in weights.items():
        contrib = {c: np.float32(x) * z[c] for c, x in w.items() if x}
        total = sum(contrib.values())
        top = _topn(total, seen, n)
        for b, u in enumerate(users):
            for r, i in enumerate(top[b], 1):
                row = {"model": model, "user_id": data.users[u], "rank": r, "item_id": data.items[i]}
                cols = {v: 0.0 for v in CONTRIB.values()}
                for c, arr in contrib.items():
                    cols[CONTRIB[c.split("_")[0]]] += float(arr[b, i])
                row.update(cols)
                row["score"] = sum(cols.values())
                rows.append(row)
    for model, fn in (raw or {}).items():
        sc = np.asarray(fn(users), dtype=np.float64)
        top = _topn(sc, seen, n)
        for b, u in enumerate(users):
            for r, i in enumerate(top[b], 1):
                rows.append({"model": model, "user_id": data.users[u], "rank": r, "item_id": data.items[i],
                             "score": float(sc[b, i])})
    return pd.DataFrame(rows)


def export_demo(out_dir: str | Path, data: CFData, stage_dir: str | Path, learn: pd.DataFrame, recs: pd.DataFrame,
                metrics_table: pd.DataFrame, params: dict, k: float, n_quotes: int = 3) -> list[str]:
    """Ghi thư mục artifact cho demo theo aspectrec.schema và trả về danh sách lỗi (rỗng = hợp lệ).

    learn: tương tác của dữ liệu học (user_id, parent_asin, timestamp ms, rating).
    """
    sd = Path(stage_dir)
    users = recs.user_id.unique()
    hist = learn[learn.user_id.isin(users)]
    item_ids = pd.Index(sorted(set(recs.item_id) | set(hist.parent_asin)))
    cnt = pd.Series(data.item_cnt, index=data.items)
    items = pd.DataFrame({"item_id": item_ids, "title": ["Sản phẩm " + i for i in item_ids],
                          "n_train": cnt.reindex(item_ids).to_numpy().astype(int)})
    items["group"] = np.where(items.n_train <= 5, "sparse", "dense")
    n_train_u = learn.groupby("user_id").size()
    ua = pd.read_csv(sd / "user_aspect.csv.gz", dtype={"user_id": str})
    ia = pd.read_csv(sd / "item_aspect.csv.gz", dtype={"item_id": str})
    ra = pd.read_csv(sd / "review_aspects.csv.gz", dtype={"user_id": str, "item_id": str, "review_id": str})
    ra_items = ra[ra.item_id.isin(item_ids)]
    ra_items = (ra_items.assign(a=ra_items.score.abs()).sort_values("a", ascending=False)
                .groupby(["item_id", "aspect"]).head(n_quotes).drop(columns="a"))
    ra_demo = pd.concat([ra[ra.user_id.isin(users)], ra_items]).drop_duplicates(["review_id", "aspect"])
    ip = ia[ia.item_id.isin(item_ids)].copy()
    ip["s"] = (ip.n_pos - ip.n_neg) / (ip.n_pos + ip.n_neg + ip.n_neu + k)
    up = ua[ua.user_id.isin(users) & (ua.w > 0)][["user_id", "aspect", "w"]]
    tables = {
        "users": pd.DataFrame({"user_id": users, "n_train": n_train_u.reindex(users).to_numpy().astype(int)}),
        "items": items,
        "history": pd.DataFrame({"user_id": hist.user_id, "item_id": hist.parent_asin,
                                 "timestamp": pd.to_datetime(hist.timestamp, unit="ms"),
                                 "rating": hist.rating.round().astype(int)}),
        "review_aspects": ra_demo, "user_profile": up, "item_profile": ip, "recs": recs, "metrics": metrics_table,
    }
    meta = {"is_fake": False, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_end": str(pd.to_datetime(data.cutoff, unit="ms")), "stage": data.stage,
            "params": {**{p: params.get("E", {}).get(p) for p in ("beta", "gamma", "lam")}, "k": k},
            "config_params": params, "source": "notebooks/aspectrec_pipeline.ipynb",
            "note": "Tên sản phẩm là mã ASIN vì bộ dữ liệu đã chia không kèm metadata sản phẩm."}
    schema.save(tables, meta, out_dir)
    loaded, meta2 = schema.load(out_dir)
    return schema.validate(loaded, meta2)


def explanation_sample(out_csv: str | Path, recs: pd.DataFrame, stage_dir: str | Path, model: str = "E",
                       n: int = 30, seed: int = 0) -> pd.DataFrame:
    """30 gợi ý của E kèm lời giải thích, để hai người chấm (mục 8.4)."""
    sd = Path(stage_dir)
    ua = pd.read_csv(sd / "user_aspect.csv.gz", dtype={"user_id": str})
    ia = pd.read_csv(sd / "item_aspect.csv.gz", dtype={"item_id": str})
    ra = pd.read_csv(sd / "review_aspects.csv.gz", dtype={"user_id": str, "item_id": str})
    pos = ra[ra.polarity == "positive"].sort_values("score", ascending=False)
    iq = pos.drop_duplicates(["item_id", "aspect"]).set_index(["item_id", "aspect"]).evidence
    uq = ra.assign(a=ra.score.abs()).sort_values("a", ascending=False).drop_duplicates(["user_id", "aspect"]) \
        .set_index(["user_id", "aspect"]).evidence
    ia["s"] = (ia.n_pos - ia.n_neg) / (ia.n_pos + ia.n_neg + ia.n_neu + 3)
    r = recs[(recs.model == model) & (recs["rank"] <= 10)].sample(frac=1, random_state=seed)
    rows = []
    for x in r.itertuples(index=False):
        w = ua[ua.user_id == x.user_id].set_index("aspect").w.to_dict()
        s = ia[ia.item_id == x.item_id].set_index("aspect").s.to_dict()
        quotes = {a: iq.get((x.item_id, a)) for a in s}
        ex = explain.explain(w, s, {a: q for a, q in quotes.items() if isinstance(q, str)},
                             {a: uq.get((x.user_id, a)) for a in w})
        if ex.aspect is None:
            continue
        rows.append({"user_id": x.user_id, "item_id": x.item_id, "rank": x.rank, "khia_canh": ex.aspect,
                     "cau_cua_nguoi_dung": ex.user_quote, "cau_bang_chung_san_pham": ex.item_quote,
                     "loi_giai_thich": ex.text, "A_bang_chung_dung (1/0)": "", "A_dung_so_thich (1/0)": "",
                     "B_bang_chung_dung (1/0)": "", "B_dung_so_thich (1/0)": ""})
        if len(rows) == n:
            break
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out


def save_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
