"""Dữ liệu cho lọc cộng tác và bộ chấm theo nhóm (mục 3.3–3.5, 8.1–8.2). Chỉ cần numpy/pandas."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aspectrec import cfdata
from aspectrec import evaluate as E


def frame(rows):
    return pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])


@pytest.fixture
def tiny():
    # i1: 6 tương tác (dày), i2: 2, i3: 1 (thưa). Mốc chia = 100.
    learn = frame([(f"u{k}", "i1", k) for k in range(6)] + [("u0", "i2", 10), ("u1", "i2", 11),
                                                           ("u2", "i3", 12), ("u0", "i2", 13)])
    target = frame([("u0", "i3", 100), ("u1", "i3", 101), ("u1", "i9", 102), ("u2", "i1", 103),  # u2-i1 lặp lại
                    ("new", "i1", 104), ("u3", "i2", 105), ("u3", "i2", 106)])
    return cfdata.build(learn, target, "val")


def test_build_groups_and_filters(tiny):
    d = tiny
    assert list(d.items) == ["i1", "i2", "i3"]
    assert d.item_cnt.tolist() == [6, 3, 1] and d.item_group.tolist() == ["dense", "sparse", "sparse"]
    assert len(d.train_u) == 9  # cặp (u0, i2) trùng chỉ tính một lần
    assert d.info["n_new_users_skipped"] == 1 and d.info["n_repeat_pairs_dropped"] == 1
    t = d.truth.assign(user=d.users[d.truth.u])
    assert set(map(tuple, t[["user", "item_id", "group"]].values)) == {
        ("u0", "i3", "sparse"), ("u1", "i3", "sparse"), ("u1", "i9", "unseen"), ("u3", "i2", "sparse")}
    assert sorted(d.seen(0).tolist()) == [0, 1]


def test_leakage_guard():
    with pytest.raises(ValueError, match="Rò rỉ"):
        cfdata.build(frame([("u", "i", 100)]), frame([("u", "i", 100)]), "val")


def test_rank_ties_broken_by_item_index():
    s = np.array([1.0, 3.0, 3.0, 2.0, -np.inf])
    assert E.rank_truth(s, np.array([1, 2, 3, 0])).tolist() == [1, 2, 3, 4]


def test_metrics_hand_computed(tiny):
    d = tiny  # người dùng chấm: u0 (i3), u1 (i3, i9 unseen), u3 (i2)
    # Điểm: i1 > i3 > i2 cho mọi người. u0 đã xem i1, i2 -> i3 đứng đầu.
    def fn(ub):
        return np.tile(np.array([3.0, 1.0, 2.0], dtype=np.float32), (len(ub), 1))

    summ, pu = E.evaluate(fn, d, ks=(1, 2))
    by = pu.set_index(["user_id", "group"])
    assert by.loc[("u0", "sparse"), "best_rank"] == 1
    # u1 đã xem i1, i2 nên i3 đứng đầu; i9 unseen không bao giờ trúng
    assert by.loc[("u1", "all"), "recall@1"] == 0.5 and by.loc[("u1", "all"), "recall@2"] == 0.5
    assert by.loc[("u1", "all"), "ndcg@10"] == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert by.loc[("u3", "sparse"), "best_rank"] == 2  # u3 đã xem i1: còn i3 (2 điểm) rồi i2 (1 điểm)
    assert by.loc[("u3", "sparse"), "ndcg@10"] == pytest.approx(1 / np.log2(3))
    s = summ.set_index("group")
    assert s.loc["unseen", "n_users"] == 1 and np.isnan(s.loc["unseen", "median_best_rank"])
    assert s.loc["sparse", "n_truth"] == 3


def test_oracle_and_popularity(tiny):
    d = tiny
    truth = d.truth[d.truth.i >= 0]

    def oracle(ub):
        s = np.zeros((len(ub), d.n_items), dtype=np.float32)
        for b, u in enumerate(ub):
            s[b, truth.loc[truth.u == u, "i"]] = 1
        return s

    s = E.evaluate(oracle, d)[0].set_index("group")
    assert s.loc["sparse", "recall@10"] == 1.0 and s.loc["unseen", "recall@100"] == 0.0
    pop = E.popularity_scores(d)(np.array([0, 1]))
    assert pop.shape == (2, 3) and pop[0].tolist() == [6, 3, 1]


def test_top_n_excludes_seen(tiny):
    d = tiny
    def fn(ub):
        return np.tile(np.array([3.0, 2.0, 1.0]), (len(ub), 1))

    top = E.top_n(fn, d, np.array([0, 3]), n=1)
    assert top[:, 0].tolist() == [2, 1]  # u0 đã xem i1, i2; u3 đã xem i1


def test_csv_export_roundtrip(tmp_path):
    for name, ts in (("train", 1), ("val", 5), ("test", 9)):
        frame([("u", f"i{ts}", ts), ("v", "i1", ts)]).to_pickle(tmp_path / f"interactions_{name}.pkl")
    cfdata.export_csv(tmp_path, tmp_path / "csv")
    a, b = cfdata.load(tmp_path, "test"), cfdata.load(tmp_path / "csv", "test")
    assert a.info == b.info and list(a.items) == list(b.items)
    assert a.n_items == 2 and a.cutoff == 9  # giai đoạn test học trên train + val
    assert not (tmp_path / "csv" / "interactions_test2.csv.gz").exists()  # test2 chỉ xuất khi có


def test_stage_test2_learns_on_all_three_splits(tmp_path):
    for name, ts in (("train", 1), ("val", 5), ("test", 9), ("test2", 13)):
        frame([("u", f"i{ts}", ts), ("v", "i1", ts)]).to_pickle(tmp_path / f"interactions_{name}.pkl")
    cfdata.export_csv(tmp_path, tmp_path / "csv")
    a, b = cfdata.load(tmp_path, "test2"), cfdata.load(tmp_path / "csv", "test2")
    assert a.info == b.info and a.stage == "test2"
    assert set(a.items) == {"i1", "i5", "i9"} and a.cutoff == 13
    assert a.truth.group.tolist() == ["unseen"]  # (u, i13) là SP mới; (v, i1) đã mua nên bị bỏ
    with pytest.raises(ValueError):
        cfdata.load(tmp_path, "test3")


def _load_script(name):
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py").replace("-", "_"), p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_select_test2_window():
    m = _load_script("15_make_test2.py")
    df = frame([
        ("u", "a", 50),     # trước cửa sổ
        ("u", "a", 120),    # lặp lại cặp đã có trước đó -> bỏ
        ("u", "b", 110),    # giữ
        ("u", "c", 205),    # sau cửa sổ -> bỏ
        ("x", "b", 130),    # người dùng ngoài cửa sổ đợt 1 -> bỏ
        ("v", "d", 150), ("v", "d", 160),  # trùng trong cửa sổ -> giữ lần đầu
        (None, "e", 140),   # thiếu user_id -> bỏ
    ])
    out = m.select_window(df, ["u", "v"], 100, 200)
    assert sorted(zip(out.user_id, out.parent_asin, out.timestamp, strict=True)) == [("u", "b", 110), ("v", "d", 150)]
