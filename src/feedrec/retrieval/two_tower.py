"""Two-tower retrieval model trained with in-batch sampled softmax and log-Q correction.

In-batch negatives are sampled in proportion to item popularity, so the plain softmax over-penalises
popular items. Subtracting log Q(item) from each logit (Yi et al., RecSys 2019) corrects for this.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import Catalog, PAD


class UserTower(nn.Module):
    def __init__(self, cat: Catalog, dim: int, item_emb: nn.Embedding):
        super().__init__()
        self.uid = nn.Embedding(cat.num_users, dim)
        self.ucat = nn.ModuleList(nn.Embedding(c, 8) for c in cat.user_cat_cards)
        self.item_emb = item_emb  # shared with the item tower for the history pooling
        self.mlp = nn.Sequential(nn.Linear(dim * 2 + 8 * len(cat.user_cat_cards), 128), nn.ReLU(), nn.Linear(128, dim))

    def forward(self, uid, ucats, hist):
        h = self.item_emb(hist)                               # [B, L, D]
        m = (hist != PAD).float().unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        x = torch.cat([self.uid(uid), pooled] + [e(ucats[:, i]) for i, e in enumerate(self.ucat)], -1)
        return F.normalize(self.mlp(x), dim=-1)


class ItemTower(nn.Module):
    def __init__(self, cat: Catalog, dim: int):
        super().__init__()
        self.iid = nn.Embedding(cat.num_items, dim, padding_idx=PAD)
        self.icat = nn.ModuleList(nn.Embedding(c, 16) for c in cat.item_cat_cards)
        self.mlp = nn.Sequential(nn.Linear(dim + 16 * len(cat.item_cat_cards), 128), nn.ReLU(), nn.Linear(128, dim))

    def forward(self, iid, icats):
        x = torch.cat([self.iid(iid)] + [e(icats[:, i]) for i, e in enumerate(self.icat)], -1)
        return F.normalize(self.mlp(x), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, cat: Catalog, dim: int = 64, temperature: float = 0.05):
        super().__init__()
        self.item = ItemTower(cat, dim)
        self.user = UserTower(cat, dim, self.item.iid)
        self.t = temperature

    def loss(self, u, i, item_ids, log_q):
        logits = u @ i.T / self.t
        if log_q is not None:
            logits = logits - log_q[None, :]
        # an item can appear twice in a batch: same-item off-diagonal entries are not negatives
        dup = (item_ids[:, None] == item_ids[None, :]) & ~torch.eye(len(u), dtype=torch.bool)
        logits = logits.masked_fill(dup, float("-inf"))
        return F.cross_entropy(logits, torch.arange(len(u)))


def train_two_tower(cat: Catalog, train, hist_rows, epochs=3, dim=64, batch=1024, lr=2e-3,
                    logq=True, seed=0, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    clicks = np.flatnonzero(train.is_click.values == 1)
    users = torch.as_tensor(train.user_id.values[clicks])
    items = torch.as_tensor(train.item.values[clicks])
    hist = torch.as_tensor(hist_rows[clicks])
    ucats = torch.as_tensor(cat.user_cats)
    icats = torch.as_tensor(cat.item_cats)
    freq = np.bincount(items.numpy(), minlength=cat.num_items).astype(np.float64) + 1.0
    log_q_all = torch.as_tensor(np.log(freq / freq.sum()), dtype=torch.float32)

    model = TwoTower(cat, dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(users)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        model.train()
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            ue = model.user(users[b], ucats[users[b]], hist[b])
            ie = model.item(items[b], icats[items[b]])
            loss = model.loss(ue, ie, items[b], log_q_all[items[b]] if logq else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        log(f"two-tower epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def item_embeddings(model: TwoTower, cat: Catalog) -> np.ndarray:
    ids = torch.arange(cat.num_items)
    return model.item(ids, torch.as_tensor(cat.item_cats)).numpy().astype(np.float32)


@torch.no_grad()
def user_embeddings(model: TwoTower, cat: Catalog, users: np.ndarray, final_hist: np.ndarray) -> np.ndarray:
    u = torch.as_tensor(users)
    return model.user(u, torch.as_tensor(cat.user_cats)[u], torch.as_tensor(final_hist[users])).numpy()
