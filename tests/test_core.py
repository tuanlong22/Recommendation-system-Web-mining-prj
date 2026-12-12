"""Hồ sơ (mục 5), kết hợp điểm (7.2), chỉ số (8) và lời giải thích (9.1)."""
import numpy as np
import pandas as pd

from aspectrec import fusion, metrics, profiles
from aspectrec.aspects import ASPECT_KEYS
from aspectrec.explain import FALLBACK, explain


def _ra():
    return pd.DataFrame([
        ("r1", "u1", "i1", "battery", "positive"),
        ("r2", "u1", "i2", "battery", "negative"),
        ("r3", "u2", "i1", "camera", "neutral"),
        ("r4", "u2", "i1", "battery", "positive"),
    ], columns=["review_id", "user_id", "item_id", "aspect", "polarity"])


def test_item_profile_smoothing():
    ip = profiles.item_profile(_ra(), k=3).set_index(["item_id", "aspect"])
    assert ip.loc[("i1", "battery"), "s"] == (2 - 0) / (2 + 0 + 0 + 3)
    assert ip.loc[("i1", "camera"), "s"] == 0.0
    assert ip.loc[("i2", "battery"), "s"] == -1 / 4


def test_user_profile_sums_to_one_and_idf_downweights_common():
    up = profiles.user_profile(_ra(), pd.Series({"u1": 2, "u2": 2, "u3": 1}))
    sums = up.groupby("user_id").w.sum()
    assert np.allclose(sums, 1.0)
    w2 = up[up.user_id == "u2"].set_index("aspect").w
    assert w2["camera"] > w2["battery"]  # battery do 2 người nhắc -> idf nhỏ hơn


def test_quality_prior_and_match():
    ip = profiles.item_profile(_ra(), k=1)
    q = profiles.quality_prior(ip)
    assert q["i1"] > 0 > q["i2"]
    W = np.zeros((1, len(ASPECT_KEYS))); W[0, 0] = 1.0  # chỉ quan tâm battery
    S = profiles.to_matrix(ip, "item_id", "s", ["i1", "i2", "i_missing"])
    m = profiles.aspect_match(W, S)
    assert m[0, 0] > 0 > m[0, 1] and m[0, 2] == 0  # thiếu hồ sơ -> 0


def test_zscore_constant_row_is_zero_and_fuse_sums():
    z = fusion.zscore_rows(np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]))
    assert np.all(z[0] == 0) and np.isclose(z[1].mean(), 0)
    comp = {"a": np.array([[1.0, 2.0, 3.0]]), "b": np.array([[3.0, 2.0, 1.0]])}
    total, contrib = fusion.fuse(comp, {"a": 1, "b": 0.5, "c": 0})
    assert np.allclose(total, contrib["a"] + contrib["b"]) and "c" not in contrib


def test_top_k_excludes_train_items_and_is_sorted():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert fusion.top_k(s, 2, [{1}]).tolist() == [[3, 2]]


def test_group_metrics():
    ranked = {"u1": ["a", "b", "c"], "u2": ["c", "a"]}
    truth = pd.DataFrame({"user_id": ["u1", "u1", "u2"], "item_id": ["b", "z", "c"]})
    m = metrics.by_group(ranked, truth, {"a": "dense", "b": "sparse", "c": "dense"}, ks=(1, 2))
    m = m.set_index(["group", "metric"]).value
    assert m[("sparse", "recall@2")] == 1.0 and m[("sparse", "recall@1")] == 0.0
    assert m[("dense", "ndcg@10")] == 1.0
    assert m[("all", "recall@2")] == (0.5 + 1.0) / 2  # "z" chưa có trong train -> unseen, tính trượt
    assert ("unseen", "recall@2") in m.index


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = metrics.bootstrap_ci(np.array([0.0, 1.0, 1.0, 0.0, 1.0]), n=200)
    assert lo <= mean <= hi


def test_explain_picks_best_positive_aspect_with_quote():
    ex = explain({"battery": 0.7, "camera": 0.3}, {"battery": 0.5, "camera": 0.9}, {"battery": "Lasts two days."})
    assert ex.aspect == "battery" and "Lasts two days." in ex.text  # camera điểm cao hơn nhưng không có câu trích


def test_explain_never_invents():
    assert explain({"battery": 1.0}, {"battery": -0.4}, {"battery": "x"}).text == FALLBACK
    assert explain({}, {"camera": 0.9}, {"camera": "x"}).text == FALLBACK
