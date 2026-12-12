"""Đồ thị dị thể và PPR theo lô (mục 6). Backend numpy chạy mọi nơi; scipy và torch so với numpy nếu có."""
import numpy as np
import pandas as pd
import pytest

from aspectrec import cfdata
from aspectrec.graph import PPR, build_graph


@pytest.fixture
def small():
    rows = [("u0", "a", 1), ("u0", "b", 2), ("u1", "b", 3), ("u1", "c", 4), ("u2", "c", 5), ("u2", "d", 6)]
    learn = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])
    target = pd.DataFrame([("u0", "c", 10), ("u2", "a", 11)], columns=["user_id", "parent_asin", "timestamp"])
    d = cfdata.build(learn, target, "val")
    ua = np.array([[2, 0], [0, 1], [1, 1]])  # 3 người dùng × 2 khía cạnh
    ip = np.array([[3, 0], [0, 0], [0, 2], [1, 0]])  # 4 sản phẩm × 2 khía cạnh
    return d, ua, ip


def closed_form(g, users, alpha):
    a = g.dense()
    deg = a.sum(1)
    p = a / np.where(deg > 0, deg, 1)[None, :]  # A · D⁻¹ (cột chuẩn hóa)
    s = np.zeros((g.n, len(users)))
    s[users, np.arange(len(users))] = 1
    r = alpha * np.linalg.solve(np.eye(g.n) - (1 - alpha) * p, s)
    return r[g.n_users:g.n_users + g.n_items].T


def test_graph_structure(small):
    d, ua, ip = small
    g = build_graph(d, ua, ip, lam=0.5)
    a = g.dense()
    assert np.allclose(a, a.T)
    assert a[0, 3] == 1  # u0 – b
    assert a[0, 3 + 4] == pytest.approx(1.0)  # u0 – khía cạnh 0: 0,5 × 2
    assert a[3 + 0, 3 + 4] == pytest.approx(1.5)  # a – khía cạnh 0: 0,5 × 3
    g0 = build_graph(d, ua, ip, lam=0.0)
    assert g0.dense()[:, -2:].sum() == 0  # λ = 0: nút khía cạnh bị cô lập


@pytest.mark.parametrize("lam", [0.0, 0.3])
def test_ppr_matches_closed_form(small, lam):
    d, ua, ip = small
    g = build_graph(d, ua, ip, lam)
    users = np.array([0, 2])
    got = PPR(g, alpha=0.15, iters=300, backend="numpy")(users)
    assert got.shape == (2, d.n_items)
    assert np.allclose(got, closed_form(g, users, 0.15), atol=1e-5)


def test_aspect_nodes_change_scores(small):
    d, ua, ip = small
    users = np.array([0])
    r0 = PPR(build_graph(d, ua, ip, 0.0), backend="numpy")(users)
    r1 = PPR(build_graph(d, ua, ip, 0.5), backend="numpy")(users)
    # u0 hay nhắc khía cạnh 0, sản phẩm d được khen ở khía cạnh 0 -> d tăng điểm khi có nút khía cạnh
    assert r1[0, 3] > r0[0, 3]


def test_bad_inputs(small):
    d, ua, ip = small
    with pytest.raises(ValueError):
        build_graph(d, -ua, ip, 0.5)
    with pytest.raises(ValueError):
        build_graph(d, ua[:2], ip, 0.5)


@pytest.mark.parametrize("backend", ["scipy", "torch"])
def test_backends_agree_with_numpy(small, backend):
    pytest.importorskip("scipy" if backend == "scipy" else "torch")
    d, ua, ip = small
    g = build_graph(d, ua, ip, 0.3)
    users = np.array([0, 1, 2])
    ref = PPR(g, iters=30, backend="numpy")(users)
    assert np.allclose(PPR(g, iters=30, backend=backend)(users), ref, atol=1e-6)
