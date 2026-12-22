"""BPR-MF, LightGCN (mục 7.1), LightCCF và CAGED (R12). Bỏ qua nếu máy không có torch; CI cài torch bản CPU."""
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


@pytest.mark.parametrize("model", ["bpr", "lightgcn", "lightccf", "caged"])
def test_training_learns_clusters(model):
    d = planted()
    cfg = cf.TrainConfig(model=model, dim=16, layers=2, lr=0.05, reg=1e-4, batch=64, epochs=30, eval_every=10,
                         patience=3, tau=0.2, ssl_lambda=0.1, caged_eps=0.1, caged_hidden=(32, 32), caged_batch=64)
    res = cf.train(cfg, d, log=lambda *_: None)
    assert res["user_emb"].shape == (d.n_users, 16) and res["item_emb"].shape == (d.n_items, 16)
    losses = [h["loss"] for h in res["history"]]
    assert losses[-1] < losses[0]
    from aspectrec import evaluate as E

    s = E.evaluate(cf.dot_scores(res["user_emb"], res["item_emb"], "cpu"), d)[0].set_index("group")
    assert s.loc["all", "recall@10"] > 0.5  # ngẫu nhiên chỉ khoảng 10/34 ≈ 0,3; theo cụm phải gần 1


# ----- LightCCF (Zhang và cộng sự, SIGIR 2025) -----

def test_na_loss_matches_formula():
    torch.manual_seed(0)
    ue, ie, tau = torch.randn(5, 4), torch.randn(5, 4), 0.3
    un = ue / ue.norm(dim=1, keepdim=True)
    inn = ie / ie.norm(dim=1, keepdim=True)
    ref = 0.0
    for b in range(5):
        num = torch.exp(un[b] @ inn[b] / tau)
        den = sum(torch.exp(un[b] @ inn[k] / tau) + torch.exp(un[b] @ un[k] / tau) for k in range(5))
        ref += -torch.log(num / den + 1e-5)
    assert float(cf.na_loss(ue, ie, tau)) == pytest.approx(float(ref / 5), rel=1e-5)


def test_lightccf_zero_layers_is_mf():
    d = planted()
    m = cf.build_model(cf.TrainConfig(model="lightccf", dim=8, layers=0), d)
    ue, ie = m.final()
    assert torch.allclose(ue, m.user.weight) and torch.allclose(ie, m.item.weight)


def test_lightccf_step_adds_weighted_na():
    d = planted()
    m = cf.build_model(cf.TrainConfig(model="lightccf", dim=8, layers=2), d)
    u, p, n = (torch.as_tensor(x[:16], dtype=torch.long) for x in (d.train_u, d.train_i, d.train_i[::-1].copy()))
    base = cf.bpr_step(m, u, p, n, 1e-4)
    ue, ie = m.final()
    full = cf.lightccf_step(m, u, p, n, 1e-4, 0.2, 2.0)
    assert float(full) == pytest.approx(float(base + 2.0 * cf.na_loss(ue[u], ie[p], 0.2)), rel=1e-5)


# ----- CAGED (Que và cộng sự, CIKM 2025) -----

def test_caged_starts_as_lightgcn_and_maps_edges():
    d = planted()
    m = cf.build_model(cf.TrainConfig(model="caged", dim=8, layers=2), d)
    ref = cf.norm_adj(d).to_dense()
    assert torch.allclose(m.adj.to_dense(), ref)
    vals = m.adj.values()
    k = torch.arange(len(d.train_u))
    u = torch.as_tensor(d.train_u, dtype=torch.long)
    i = torch.as_tensor(d.train_i, dtype=torch.long) + d.n_users
    assert torch.allclose(vals[m.pos_ui[k]], ref[u, i]) and torch.allclose(vals[m.pos_iu[k]], ref[i, u])
    assert m.cbar == pytest.approx(float((1 / ref[ref > 0]).mean()), rel=1e-5)


class _StubVAE(torch.nn.Module):
    """Trọng số = chuẩn của điều kiện c, để kiểm tra cạnh nào dùng điều kiện nào."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def loss(self, x, c):
        return (self.p * x.sum()).sum()

    def weight(self, x, c, scvar, beta):
        return c.norm(dim=1)


def test_caged_update_formula_and_direction():
    d = planted()
    cfg = cf.TrainConfig(model="caged", dim=8, layers=2, caged_eps=0.3, caged_batch=7)
    m = cf.build_model(cfg, d)
    g_before = m.adj.values().clone()
    with torch.no_grad():
        pu, pi = m.final()
    vae = _StubVAE()
    m.caged_update(vae, torch.optim.Adam(vae.parameters(), lr=1e-3), cfg)
    w = torch.empty_like(g_before)
    w[m.pos_ui] = pu[m.edge_u].norm(dim=1)   # cạnh (u, i): điều kiện là người dùng u
    w[m.pos_iu] = pi[m.edge_i].norm(dim=1)   # cạnh (i, u): điều kiện là sản phẩm i
    expect = 0.7 * g_before + 0.3 * m.cbar * m.g0 * w
    assert torch.allclose(m.adj.values(), expect, atol=1e-6)
    assert torch.equal(m.adj.indices(), cf.norm_adj(d).indices())


def test_caged_vae_weights_in_unit_interval():
    torch.manual_seed(0)
    vae = cf.CagedVAE(8, hidden=(16, 16))
    x, c = torch.randn(10, 8), torch.randn(10, 8)
    w = vae.weight(x, c, 1.0, 1.0)
    assert w.shape == (10,) and bool(((w > 0) & (w <= 1)).all())
    assert float(vae.loss(x, c)) > 0


def test_caged_fixed_schedule_replays_updates():
    d = planted()
    base = dict(model="caged", dim=8, layers=2, lr=0.05, batch=64, epochs=4, early_stop=False,
                caged_hidden=(16,), caged_batch=64)
    with pytest.raises(ValueError):
        cf.train(cf.TrainConfig(**base), d, log=lambda *_: None)
    res = cf.train(cf.TrainConfig(**base, caged_updates=(2, 3)), d, log=lambda *_: None)
    assert [h["epoch"] for h in res["history"] if h.get("caged_update")] == [2, 3]
    assert res["caged_updates"] == [2, 3] and res["best_epoch"] == 4


def test_caged_early_stop_records_updates_before_best():
    d = planted()
    cfg = cf.TrainConfig(model="caged", dim=8, layers=2, lr=0.05, batch=64, epochs=12, eval_every=2, patience=3,
                         caged_hidden=(16,), caged_batch=64)
    res = cf.train(cfg, d, log=lambda *_: None)
    done = [h["epoch"] for h in res["history"] if h.get("caged_update")]
    assert done and all(e % 2 == 0 for e in done)
    assert res["caged_updates"] == [e for e in done if e < res["best_epoch"]]
