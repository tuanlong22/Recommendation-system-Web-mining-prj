"""BPR-MF và LightGCN (mục 7.1 của đề xuất), viết thẳng bằng PyTorch.

Không dùng RecBole: nhóm cần tự giữ cách chia theo thời gian, chấm theo nhóm thưa/dày bằng cùng một
bộ chấm (aspectrec.evaluate) và lấy embedding ra để gộp điểm ở mục 7.2. Mô hình chỉ khoảng 150 dòng.

LightGCN theo He và cộng sự (SIGIR 2020): không có ma trận biến đổi và hàm kích hoạt; embedding cuối
là trung bình embedding của các lớp 0..K trên đồ thị người dùng–sản phẩm chuẩn hóa D^-1/2 A D^-1/2.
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
    model: str = "lightgcn"      # "bpr" hoặc "lightgcn"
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
    raise ValueError(f"model phải là 'bpr' hoặc 'lightgcn', nhận {cfg.model!r}")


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

    Trả về dict: user_emb, item_emb, best_epoch, history (list dict), config.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, data).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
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
            loss = bpr_step(model, *tens, cfg.reg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        row = {"epoch": ep, "loss": tot / n, "sec": round(time.time() - t0, 1)}
        if cfg.early_stop and (ep % cfg.eval_every == 0 or ep == cfg.epochs):
            ue, ie = embeddings(model)
            summ, _ = E.evaluate(dot_scores(ue, ie), eval_data)
            al = summ.set_index("group")
            row.update({"ndcg@10": float(al.loc["all", "ndcg@10"]), "recall@20": float(al.loc["all", "recall@20"]),
                        "ndcg@10_sparse": float(al.loc["sparse", "ndcg@10"]) if "sparse" in al.index else np.nan})
            if row["ndcg@10"] > best:
                best, best_epoch, bad = row["ndcg@10"], ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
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
    return {"user_emb": ue, "item_emb": ie, "best_epoch": best_epoch, "history": hist, "config": asdict(cfg)}
