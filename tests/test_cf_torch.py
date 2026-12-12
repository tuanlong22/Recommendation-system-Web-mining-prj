"""BPR-MF và LightGCN (mục 7.1). Bỏ qua nếu máy không có torch; CI trên Ubuntu cài torch bản CPU."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from aspectrec import cf, cfdata  # noqa: E402


def planted(n_users=60, n_items=40, seed=0):
    """Hai cụm: người dùng chẵn mua sản phẩm 0–19, người dùng lẻ mua 20–39. Val lấy trong cùng cụm."""
    rng = np.random.default_rng(seed)
    learn, target = [], []
    for u in range(n_users):
        base = 0 if u % 2 == 0 else n_items // 2
        its = rng.choice(np.arange(base, base + n_items // 2), size=8, replace=False)
        learn += [(f"u{u}", f"i{i:02d}", 1) for i in its[:6]]
        target += [(f"u{u}", f"i{i:02d}", 10) for i in its[6:]]
    cols = ["user_id", "parent_asin", "timestamp"]
    return cfdata.build(pd.DataFrame(learn, columns=cols), pd.DataFrame(target, columns=cols), "val")


def test_norm_adj_symmetric_normalized():
    d = planted()
    a = cf.norm_adj(d).to_dense()
    assert torch.allclose(a, a.T)
    deg = (a > 0).sum(1).float()
    u, i = int(d.train_u[0]), int(d.train_i[0]) + d.n_users
    assert a[u, i] == pytest.approx(float(1 / torch.sqrt(deg[u] * deg[i])), rel=1e-5)


def test_lightgcn_matches_dense_propagation():
    d = planted()
    m = cf.build_model(cf.TrainConfig(model="lightgcn", dim=8, layers=2), d)
    ue, ie = m.final()
    a = cf.norm_adj(d).to_dense()
    e0 = torch.cat([m.user.weight, m.item.weight])
    ref = (e0 + a @ e0 + a @ a @ e0) / 3
    assert torch.allclose(torch.cat([ue, ie]), ref, atol=1e-5)


def test_negatives_never_seen():
    d = planted()
    rng = np.random.default_rng(1)
    users = np.repeat(np.arange(d.n_users), 50)
    neg = cf.sample_negatives(d, users, rng, tries=30)
    seen = set(zip(d.train_u.tolist(), d.train_i.tolist(), strict=True))
    assert not any((u, n) in seen for u, n in zip(users.tolist(), neg.tolist(), strict=True))


@pytest.mark.parametrize("model", ["bpr", "lightgcn"])
def test_training_learns_clusters(model):
    d = planted()
    cfg = cf.TrainConfig(model=model, dim=16, layers=2, lr=0.05, reg=1e-4, batch=64, epochs=30, eval_every=10,
                         patience=3)
    res = cf.train(cfg, d, log=lambda *_: None)
    assert res["user_emb"].shape == (d.n_users, 16) and res["item_emb"].shape == (d.n_items, 16)
    losses = [h["loss"] for h in res["history"]]
    assert losses[-1] < losses[0]
    from aspectrec import evaluate as E

    s = E.evaluate(cf.dot_scores(res["user_emb"], res["item_emb"], "cpu"), d)[0].set_index("group")
    assert s.loc["all", "recall@10"] > 0.5  # ngẫu nhiên chỉ khoảng 10/34 ≈ 0,3; theo cụm phải gần 1
