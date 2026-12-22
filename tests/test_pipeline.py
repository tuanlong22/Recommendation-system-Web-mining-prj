"""Bước 3–6 đầu–cuối trên dữ liệu tổng hợp nhỏ: lưới A–E, chọn tham số, bootstrap, xuất demo hợp lệ."""
import numpy as np
import pandas as pd
import pytest

from aspectrec import cfdata, stageio
from aspectrec import evaluate as E
from aspectrec import pipeline as P
from aspectrec.aspects import ASPECT_KEYS

SMALL = {"beta": (0.3, 1.0), "gamma": (0.5,), "lam": (0.3,), "k": (3,)}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    rng = np.random.default_rng(0)
    nu, ni = 40, 30
    learn, target, ra = [], [], []
    for u in range(nu):
        its = rng.choice(ni, size=5, replace=False)
        for t, i in enumerate(its[:4]):
            learn.append((f"u{u}", f"i{i:02d}", 1672531200000 + t, 5))  # 1/1/2023
            a = ASPECT_KEYS[(u + i) % 4]
            ra.append((f"R{u}_{t}", f"u{u}", f"i{i:02d}", "2023-01-01T00:00:00", a,
                       "positive" if (i % 3) else "negative", 0.5, f"câu về {a}"))
        target.append((f"u{u}", f"i{its[4]:02d}", 1675000000000, 4))  # 29/1/2023
    cols = ["user_id", "parent_asin", "timestamp", "rating"]
    learn, target = pd.DataFrame(learn, columns=cols), pd.DataFrame(target, columns=cols)
    data = cfdata.build(learn, target, "test")
    ra = pd.DataFrame(ra, columns=["review_id", "user_id", "item_id", "timestamp", "aspect", "polarity", "score",
                                   "evidence"])
    sd = tmp_path_factory.mktemp("stage")
    ua, ia = stageio.aspect_tables(ra, learn.groupby("user_id").size())
    ua.to_csv(sd / "user_aspect.csv.gz", index=False)
    ia.to_csv(sd / "item_aspect.csv.gz", index=False)
    ra.to_csv(sd / "review_aspects.csv.gz", index=False)
    asp = stageio.load(sd, data)
    emb = (rng.normal(size=(data.n_users, 8)), rng.normal(size=(data.n_items, 8)))
    comps = P.components(data, emb, asp, lams=(0.0, 0.3), ks=(3,), backend="numpy")
    return data, learn, sd, asp, comps


def test_combo_table_counts():
    t = P.combo_table()
    n = t.config.value_counts()
    assert n["A"] == 1 and n["B"] == 4 and n["C"] == 12 and n["D"] == 8 and n["D'"] == 8 and n["E"] == 96
    assert t.combo.is_unique


def test_grid_matches_single_evaluation(world):
    data, _, _, _, comps = world
    table = P.combo_table(SMALL)
    res, pu = P.run_grid(data, comps, table, batch=16, log=None)
    a = res.set_index("combo").loc["A"]
    ref, _ = E.evaluate(comps["lgcn"], data)
    assert a["ndcg@10 all"] == pytest.approx(ref.set_index("group").loc["all", "ndcg@10"])
    best = P.select(res)
    assert set(best.index) >= set(P.CONFIGS)
    params = P.params_of(best)
    back = P.table_from_params({c: params[c] for c in P.CONFIGS})
    w = dict(zip(table.combo, table.weights, strict=True))
    for c in P.CONFIGS:
        assert back.set_index("combo").loc[c, "weights"] == w[best.loc[c, "combo"]]
    bs = P.bootstrap({c: pu[best.loc[c, "combo"]] for c in P.CONFIGS}, n=50)
    assert {"E − A", "D − D'"} <= set(bs["so sánh"])


def test_demo_export_is_valid(world, tmp_path):
    data, learn, sd, asp, comps = world
    weights = {"A": {"lgcn": 1.0}, "E": {"lgcn": 1.0, "ppr_l0.3": 0.3, "aspect_k3": 0.5},
               "D'": {"lgcn": 1.0, "quality_k3": 0.5}}
    users = P.demo_users(data, n=10)
    recs = P.demo_recs(data, comps, weights, users, n=5, raw={"POP": E.popularity_scores(data)})
    assert set(recs.model) == {"A", "E", "D'", "POP"}
    met = P.metrics_long({"A": E.evaluate(comps["lgcn"], data)[1]}, n=20)
    params = {"E": {"beta": 0.3, "gamma": 0.5, "lam": 0.3, "k": 3.0}}
    errors = P.export_demo(tmp_path / "demo", data, sd, learn, recs, met, params, k=3)
    assert errors == []
    ex = P.explanation_sample(tmp_path / "x.csv", recs, sd, n=5)
    assert len(ex) <= 5 and (tmp_path / "x.csv").exists()


def test_user_groups_follow_bounds():
    rows = []
    for u, n in (("a", 1), ("b", 3), ("c", 4), ("d", 5), ("e", 6), ("f", 9)):
        rows += [(u, f"{u}{t}", 1672531200000 + t, 5) for t in range(n)]
    learn = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp", "rating"])
    target = pd.DataFrame([("a", "a0", 1675000000000, 5)], columns=learn.columns)
    data = cfdata.build(learn, target, "test")
    got = dict(zip(data.users, P.user_groups(data), strict=True))
    assert got == {"a": "≤3", "b": "≤3", "c": "4–5", "d": "4–5", "e": "≥6", "f": "≥6"}
    beta = dict(zip(data.users, P.adaptive_beta(data, {"≤3": 0.0, "4–5": 0.5, "≥6": 2.0}), strict=True))
    assert beta == {"a": 0.0, "b": 0.0, "c": 0.5, "d": 0.5, "e": 2.0, "f": 2.0}
    with pytest.raises(ValueError):
        P.adaptive_beta(data, {"≤3": 0.0})


def test_adaptive_beta_matches_scalar_when_constant(world):
    data, _, _, _, comps = world
    params = {
        "B-new": {"config": "B", "beta": 1.0, "lam": 0.0},
        "B-adapt": {"config": "B", "lam": 0.0, "beta_by_group": {"≤3": 1.0, "4–5": 1.0, "≥6": 1.0}},
        "B-adapt-0": {"config": "B", "lam": 0.0, "beta_by_group": {"≤3": 0.0, "4–5": 0.0, "≥6": 0.0}},
        "A": {"config": "A"},
    }
    tab = P.table_from_params(params, data=data)
    assert tab.set_index("combo").loc["B-new", "weights"] == {"lgcn": 1.0, "ppr_l0": 1.0}
    res, _ = P.run_grid(data, comps, tab, batch=16, log=None)
    r = res.set_index("combo")
    cols = ["ndcg@10 all", "recall@100 all"]
    assert (r.loc["B-adapt", cols] == r.loc["B-new", cols]).all()
    assert (r.loc["B-adapt-0", cols] == r.loc["A", cols]).all()
    with pytest.raises(ValueError):
        P.table_from_params({"B-adapt": params["B-adapt"]})


def test_bootstrap_did_matches_manual():
    rng = np.random.default_rng(1)
    users = np.arange(30)
    frames = {}
    for name in ("x1", "y1", "x2", "y2", "lẻ"):
        v = rng.random(30)
        frames[name] = pd.DataFrame({"u": users, "group": "all", "ndcg@10": v, "recall@100": v / 2})
    frames["y2"] = frames["y2"].iloc[:25]  # người dùng 25–29 thiếu ở y2: phải bị loại
    out = P.bootstrap_did(frames, [("x1", "y1", "x2", "y2"), ("x1", "y1", "x2", "không có")], groups=("all",), n=200)
    assert len(out) == 2 and set(out.metric) == {"ndcg@10", "recall@100"}
    r = out.set_index("metric").loc["ndcg@10"]
    f = {k: d.set_index("u")["ndcg@10"].loc[:24] for k, d in frames.items()}
    manual = ((f["x1"] - f["y1"]) - (f["x2"] - f["y2"])).mean()
    assert r["delta"] == pytest.approx(manual) and r["n_users"] == 25
    assert r["hiệu 1"] - r["hiệu 2"] == pytest.approx(manual)
    assert r["ci_low"] <= r["delta"] <= r["ci_high"]
