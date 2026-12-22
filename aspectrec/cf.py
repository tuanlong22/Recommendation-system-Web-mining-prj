"""BPR-MF, LightGCN (mục 7.1 của đề xuất) và hai baseline năm 2025 (R12), viết thẳng bằng PyTorch.

Không dùng RecBole: nhóm cần tự giữ cách chia theo thời gian, chấm theo nhóm thưa/dày bằng cùng một
bộ chấm (aspectrec.evaluate) và lấy embedding ra để gộp điểm ở mục 7.2. Mô hình chỉ khoảng 150 dòng.

LightGCN theo He và cộng sự (SIGIR 2020): không có ma trận biến đổi và hàm kích hoạt; embedding cuối
là trung bình embedding của các lớp 0..K trên đồ thị người dùng–sản phẩm chuẩn hóa D^-1/2 A D^-1/2.

Hai baseline của R12 (docs/KE_HOACH_THI_NGHIEM_2.md) được cài lại theo bài báo và code chính thức; chỗ hai
nguồn khác nhau thì theo code, trừ khi code dùng tập test để quyết định (ghi rõ ở từng lớp):
- LightCCF (Zhang và cộng sự, SIGIR 2025): LightGCN + loss tương phản gom láng giềng (NA).
- CAGED (Que và cộng sự, CIKM 2025): LightGCN có trọng số gom láng giềng do một VAE có điều kiện ước lượng,
  cập nhật đồ thị theo động lượng để giảm thiên lệch độ phổ biến.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from aspectrec import evaluate as E
from aspectrec.cfdata import CFData


@dataclass
class TrainConfig:
    model: str = "lightgcn"      # "bpr", "lightgcn", "lightccf" hoặc "caged"
    dim: int = 64
    layers: int = 3              # chỉ dùng cho LightGCN
    lr: float = 1e-3
    reg: float = 1e-4            # L2 trên embedding gốc của các dòng trong batch
    batch: int = 4096
    epochs: int = 300
    eval_every: int = 5
    patience: int = 6            # số lần chấm liên tiếp không tăng NDCG@10 thì dừng
    early_stop: bool = True      # False khi học lại trên train + val với số epoch cố định
    seed: int = 0
    # LightCCF: nhiệt độ τ và trọng số α của loss NA (tên ssl_lambda theo code chính thức)
    tau: float = 0.25
    ssl_lambda: float = 1.0
    # CAGED: hệ số động lượng ε, lr của VAE, hai hệ số λ (sc_var) và β trong điểm trọng số, kích thước VAE
    caged_eps: float = 1e-2
    caged_lr: float = 5e-4
    caged_scvar: float = 1.0
    caged_beta: float = 1.0
    caged_hidden: tuple[int, ...] = (512, 1024, 512)
    caged_batch: int = 2048
    # Lịch cập nhật đồ thị của CAGED khi không early stop (học lại với số epoch cố định): các epoch cập nhật
    # lấy từ lần chạy trên validation. Khi early stop, đồ thị cập nhật mỗi lần NDCG@10 validation tăng.
    caged_updates: tuple[int, ...] | None = None


class MF(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)

    def final(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.user.weight, self.item.weight


class LightGCN(MF):
    def __init__(self, n_users: int, n_items: int, dim: int, layers: int, adj: torch.Tensor):
        super().__init__(n_users, n_items, dim)
        self.layers = layers
        self.register_buffer("adj", adj)

    def final(self) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.cat([self.user.weight, self.item.weight])
        out = e
        for _ in range(self.layers):
            e = torch.sparse.mm(self.adj, e)
            out = out + e
        out = out / (self.layers + 1)
        return out[: self.user.num_embeddings], out[self.user.num_embeddings:]


class LightCCF(LightGCN):
    """LightCCF (Zhang và cộng sự, SIGIR 2025). layers = 0 là biến thể LightCCF-0 (không lan truyền).

    Bộ mã hóa giống LightGCN; khác ở loss (xem lightccf_step) và cách khởi tạo Xavier đều như code chính thức.
    """

    def __init__(self, n_users: int, n_items: int, dim: int, layers: int, adj: torch.Tensor):
        super().__init__(n_users, n_items, dim, layers, adj)
        nn.init.xavier_uniform_(self.user.weight)
        nn.init.xavier_uniform_(self.item.weight)


def na_loss(ue: torch.Tensor, ie: torch.Tensor, tau: float) -> torch.Tensor:
    """Loss gom láng giềng (NA) của LightCCF, đúng như code chính thức (utility/losses.py).

    ue, ie: embedding đã lan truyền của người dùng và sản phẩm dương trong batch (cùng số dòng B).
    Mẫu số gồm mọi sản phẩm dương và mọi người dùng trong batch, kể cả cặp của chính dòng đó.
    """
    ue = nn.functional.normalize(ue, dim=-1)
    ie = nn.functional.normalize(ie, dim=-1)
    pos = torch.exp((ue * ie).sum(-1) / tau)
    tot = torch.exp(ue @ ie.T / tau).sum(1) + torch.exp(ue @ ue.T / tau).sum(1)
    return -torch.log(pos / tot + 1e-5).mean()


def lightccf_step(model: LightCCF, u, p, n, reg: float, tau: float, ssl_lambda: float) -> torch.Tensor:
    ue, ie = model.final()
    pos = (ue[u] * ie[p]).sum(-1)
    neg = (ue[u] * ie[n]).sum(-1)
    loss = -torch.nn.functional.logsigmoid(pos - neg).mean()
    l2 = (model.user.weight[u].pow(2).sum() + model.item.weight[p].pow(2).sum()
          + model.item.weight[n].pow(2).sum()) / (2 * len(u))
    return loss + reg * l2 + ssl_lambda * na_loss(ue[u], ie[p], tau)


def _mlp(sizes: list[int]) -> nn.Sequential:
    """Các lớp Linear nối bằng Tanh, không có hàm kích hoạt sau lớp cuối (như code CAGED)."""
    mods: list[nn.Module] = []
    for k in range(len(sizes) - 1):
        mods.append(nn.Linear(sizes[k], sizes[k + 1]))
        if k < len(sizes) - 2:
            mods.append(nn.Tanh())
    return nn.Sequential(*mods)


class CagedVAE(nn.Module):
    """VAE có điều kiện của CAGED: tái tạo embedding láng giềng x từ điều kiện c (embedding nút trung tâm)."""

    def __init__(self, dim: int, hidden: tuple[int, ...] = (512, 1024, 512), latent: int | None = None):
        super().__init__()
        latent = latent or dim
        self.enc = _mlp([2 * dim, *hidden])
        self.mu = nn.Linear(hidden[-1], latent)
        self.logvar = nn.Linear(hidden[-1], latent)
        self.dec = _mlp([latent + dim, *hidden, dim])

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        h = self.enc(torch.cat([x, c], -1))
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.dec(torch.cat([z, c], -1)), mu, logvar

    @staticmethod
    def _kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

    def loss(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """ELBO như code chính thức: tổng bình phương lỗi tái tạo + KL, cộng trên cả batch."""
        xh, mu, logvar = self(x, c)
        return (x - xh).pow(2).sum() + self._kl(mu, logvar).sum()

    @torch.no_grad()
    def weight(self, x: torch.Tensor, c: torch.Tensor, scvar: float, beta: float) -> torch.Tensor:
        """Trọng số gom láng giềng exp(-(λ·lỗi tái tạo + β·KL)), một mẫu z cho mỗi cạnh như code chính thức."""
        xh, mu, logvar = self(x, c)
        return torch.exp(-(scvar * (x - xh).pow(2).sum(-1) + beta * self._kl(mu, logvar).sum(-1)))


class CAGED(LightGCN):
    """CAGED (Que và cộng sự, CIKM 2025) trên nền LightGCN.

    Ma trận lan truyền khởi đầu là D^-1/2 A D^-1/2 (G0). Mỗi lần cập nhật: học VAE một lượt trên các cạnh
    train, lấy trọng số W cho từng cạnh có hướng, rồi G ← (1 − ε)·G + ε·c̄·(G0 ⊙ W), với c̄ là trung bình
    sqrt(d_u d_i) trên các cạnh (theo code chính thức). Cạnh (u, i) dùng x = p_i, c = p_u; cạnh (i, u) ngược lại.

    Khác code chính thức ở một điểm: code cập nhật đồ thị khi Recall@20 trên TẬP TEST tăng. Ở đây điều kiện là
    NDCG@10 trên validation tăng (giống bài báo), và khi học lại với số epoch cố định thì phát lại đúng lịch
    cập nhật đã ghi ở validation (TrainConfig.caged_updates).
    """

    def __init__(self, n_users: int, n_items: int, dim: int, layers: int, data: CFData):
        nu, n = n_users, n_users + n_items
        tu = torch.as_tensor(data.train_u, dtype=torch.long)
        ti = torch.as_tensor(data.train_i, dtype=torch.long)
        rows, cols = torch.cat([tu, ti + nu]), torch.cat([ti + nu, tu])
        order = torch.argsort(rows * n + cols)
        pos = torch.empty_like(order)
        pos[order] = torch.arange(len(order))
        rows, cols = rows[order], cols[order]
        deg = torch.bincount(rows, minlength=n).float()
        dinv = deg.pow(-0.5)
        dinv[torch.isinf(dinv)] = 0
        g0 = dinv[rows] * dinv[cols]
        adj = torch.sparse_coo_tensor(torch.stack([rows, cols]), g0, (n, n)).coalesce()
        super().__init__(n_users, n_items, dim, layers, adj)
        if not torch.equal(adj.indices(), torch.stack([rows, cols])):
            raise RuntimeError("Thứ tự cạnh của ma trận thưa không như mong đợi")
        self.register_buffer("g0", g0.clone())
        self.register_buffer("edge_u", tu)
        self.register_buffer("edge_i", ti)
        self.register_buffer("pos_ui", pos[: len(tu)].clone())  # vị trí giá trị của cạnh (u, nu + i) trong adj
        self.register_buffer("pos_iu", pos[len(tu):].clone())   # vị trí giá trị của cạnh (nu + i, u)
        self.cbar = float((1.0 / g0).mean())

    def set_values(self, vals: torch.Tensor) -> None:
        self.adj = torch.sparse_coo_tensor(self.adj.indices(), vals, self.adj.shape).coalesce()

    def caged_update(self, vae: CagedVAE, opt: torch.optim.Optimizer, cfg: TrainConfig) -> dict:
        self.eval()
        with torch.no_grad():
            pu, pi = (t.detach() for t in self.final())
        n_e = len(self.edge_u)
        vae.train()
        tot = 0.0
        perm = torch.randperm(n_e, device=pu.device)
        for s in range(0, n_e, cfg.caged_batch):
            b = perm[s:s + cfg.caged_batch]
            xu, xi = pu[self.edge_u[b]], pi[self.edge_i[b]]
            for x, c in ((xi, xu), (xu, xi)):
                loss = vae.loss(x, c)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
        vae.eval()
        w = torch.empty_like(self.g0)
        for s in range(0, n_e, cfg.caged_batch):
            b = torch.arange(s, min(s + cfg.caged_batch, n_e), device=pu.device)
            xu, xi = pu[self.edge_u[b]], pi[self.edge_i[b]]
            w[self.pos_ui[b]] = vae.weight(xi, xu, cfg.caged_scvar, cfg.caged_beta)
            w[self.pos_iu[b]] = vae.weight(xu, xi, cfg.caged_scvar, cfg.caged_beta)
        eps = cfg.caged_eps
        self.set_values((1 - eps) * self.adj.values() + eps * self.cbar * self.g0 * w)
        return {"vae_loss": tot / max(1, 2 * n_e), "w_mean": float(w.mean())}


def norm_adj(data: CFData) -> torch.Tensor:
    """Ma trận kề đối xứng D^-1/2 A D^-1/2 của đồ thị hai phía (n_users + n_items)."""
    nu = data.n_users
    u = torch.as_tensor(data.train_u, dtype=torch.long)
    i = torch.as_tensor(data.train_i, dtype=torch.long) + nu
    rows, cols = torch.cat([u, i]), torch.cat([i, u])
    n = nu + data.n_items
    deg = torch.bincount(rows, minlength=n).float()
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0
    vals = dinv[rows] * dinv[cols]
    return torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()


def build_model(cfg: TrainConfig, data: CFData) -> MF:
    if cfg.model == "bpr":
        return MF(data.n_users, data.n_items, cfg.dim)
    if cfg.model == "lightgcn":
        return LightGCN(data.n_users, data.n_items, cfg.dim, cfg.layers, norm_adj(data))
    if cfg.model == "lightccf":
        return LightCCF(data.n_users, data.n_items, cfg.dim, cfg.layers, norm_adj(data))
    if cfg.model == "caged":
        return CAGED(data.n_users, data.n_items, cfg.dim, cfg.layers, data)
    raise ValueError(f"model phải là 'bpr', 'lightgcn', 'lightccf' hoặc 'caged', nhận {cfg.model!r}")


def sample_negatives(data: CFData, users: np.ndarray, rng: np.random.Generator, tries: int = 10) -> np.ndarray:
    """Lấy mẫu đều một sản phẩm người dùng chưa tương tác cho mỗi dòng (thử lại tối đa `tries` lần)."""
    seen_keys = data.train_u.astype(np.int64) * data.n_items + data.train_i  # đã sắp tăng dần
    neg = rng.integers(0, data.n_items, size=len(users))
    for _ in range(tries):
        key = users.astype(np.int64) * data.n_items + neg
        pos = np.searchsorted(seen_keys, key)
        bad = (pos < len(seen_keys)) & (seen_keys[np.minimum(pos, len(seen_keys) - 1)] == key)
        if not bad.any():
            break
        neg[bad] = rng.integers(0, data.n_items, size=int(bad.sum()))
    return neg


def bpr_step(model: MF, u, p, n, reg: float) -> torch.Tensor:
    ue, ie = model.final()
    pos = (ue[u] * ie[p]).sum(-1)
    neg = (ue[u] * ie[n]).sum(-1)
    loss = -torch.nn.functional.logsigmoid(pos - neg).mean()
    l2 = (model.user.weight[u].pow(2).sum() + model.item.weight[p].pow(2).sum()
          + model.item.weight[n].pow(2).sum()) / (2 * len(u))
    return loss + reg * l2


@torch.no_grad()
def embeddings(model: MF) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ue, ie = model.final()
    return ue.float().cpu().numpy(), ie.float().cpu().numpy()


def dot_scores(user_emb: np.ndarray, item_emb: np.ndarray, device: str | None = None):
    """score_fn cho aspectrec.evaluate: điểm = tích vô hướng, tính trên GPU nếu có."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    U = torch.as_tensor(user_emb, device=dev)
    It = torch.as_tensor(item_emb, device=dev).T.contiguous()

    def fn(ub: np.ndarray) -> np.ndarray:
        idx = torch.as_tensor(np.asarray(ub), dtype=torch.long, device=dev)
        return (U[idx] @ It).cpu().numpy()

    return fn


def train(cfg: TrainConfig, data: CFData, eval_data: CFData | None = None, log=print) -> dict:
    """Huấn luyện; nếu early_stop thì chấm NDCG@10 (nhóm all) mỗi eval_every epoch và giữ bản tốt nhất.

    Trả về dict: user_emb, item_emb, best_epoch, history (list dict), config; với CAGED thêm caged_updates
    (các epoch đã cập nhật đồ thị trước epoch tốt nhất, dùng làm lịch khi học lại với số epoch cố định).
    """
    caged = cfg.model == "caged"
    if caged and not cfg.early_stop and cfg.caged_updates is None:
        raise ValueError("CAGED không early stop cần caged_updates (lịch cập nhật lấy từ lần chạy validation)")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, data).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if caged:
        vae = CagedVAE(cfg.dim, tuple(cfg.caged_hidden)).to(dev)
        vae_opt = torch.optim.Adam(vae.parameters(), lr=cfg.caged_lr)
        replay = set(cfg.caged_updates or ())
    updates: list[int] = []
    eval_data = eval_data or data
    n = len(data.train_u)
    hist, best, best_state, best_epoch, bad = [], -1.0, None, 0, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        order = rng.permutation(n)
        for s in range(0, n, cfg.batch):
            b = order[s:s + cfg.batch]
            u, p = data.train_u[b], data.train_i[b]
            neg = sample_negatives(data, u, rng)
            tens = [torch.as_tensor(x, dtype=torch.long, device=dev) for x in (u, p, neg)]
            if cfg.model == "lightccf":
                loss = lightccf_step(model, *tens, cfg.reg, cfg.tau, cfg.ssl_lambda)
            else:
                loss = bpr_step(model, *tens, cfg.reg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        row = {"epoch": ep, "loss": tot / n, "sec": round(time.time() - t0, 1)}
        improved = False
        if cfg.early_stop and (ep % cfg.eval_every == 0 or ep == cfg.epochs):
            ue, ie = embeddings(model)
            summ, _ = E.evaluate(dot_scores(ue, ie), eval_data)
            al = summ.set_index("group")
            row.update({"ndcg@10": float(al.loc["all", "ndcg@10"]), "recall@20": float(al.loc["all", "recall@20"]),
                        "ndcg@10_sparse": float(al.loc["sparse", "ndcg@10"]) if "sparse" in al.index else np.nan})
            if row["ndcg@10"] > best:
                improved = True
                best, best_epoch, bad = row["ndcg@10"], ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
        if caged and (improved if cfg.early_stop else ep in replay):
            row.update(model.caged_update(vae, vae_opt, cfg))
            row["caged_update"] = 1
            updates.append(ep)
        hist.append(row)
        log(" · ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if cfg.early_stop and bad >= cfg.patience:
            log(f"Dừng sớm ở epoch {ep}; tốt nhất ở epoch {best_epoch} (NDCG@10 = {best:.4f})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = cfg.epochs
    ue, ie = embeddings(model)
    res = {"user_emb": ue, "item_emb": ie, "best_epoch": best_epoch, "history": hist, "config": asdict(cfg)}
    if caged:
        res["caged_updates"] = [e for e in updates if e < best_epoch]
    return res
