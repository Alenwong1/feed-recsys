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
    """User tower. `encoder="mean"` averages the embeddings of the last clicks; `encoder="transformer"`
    runs a small self-attention encoder over them with learned position embeddings (position 0 = most
    recent click) and pools with the most recent click as the query, so order and recency matter."""

    def __init__(self, cat: Catalog, dim: int, item_emb: nn.Embedding, encoder: str = "mean", hist_len: int = 30,
                 layers: int = 2, heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.uid = nn.Embedding(cat.num_users, dim)
        self.ucat = nn.ModuleList(nn.Embedding(c, 8) for c in cat.user_cat_cards)
        self.item_emb = item_emb  # shared with the item tower
        self.encoder = encoder
        if encoder == "transformer":
            self.pos = nn.Embedding(hist_len, dim)
            layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)
        n_seq = 3 if encoder == "transformer" else 1
        self.mlp = nn.Sequential(nn.Linear(dim * (1 + n_seq) + 8 * len(cat.user_cat_cards), 128), nn.ReLU(), nn.Linear(128, dim))

    def forward(self, uid, ucats, hist):
        h = self.item_emb(hist)                               # [B, L, D]
        mask = hist != PAD
        m = mask.float().unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        feats = [self.uid(uid), pooled]
        if self.encoder == "transformer":
            x = h + self.pos.weight[None, : h.shape[1]]
            # rows with an empty history would be fully masked (NaN): let them attend to position 0
            pad = ~mask
            pad = pad & ~(pad.all(1, keepdim=True) & (torch.arange(h.shape[1], device=h.device)[None, :] == 0))
            z = self.norm(self.tf(x, src_key_padding_mask=pad)) * m
            feats += [z[:, 0], z.sum(1) / m.sum(1).clamp(min=1.0)]   # most recent position + mean of encoded
        x = torch.cat(feats + [e(ucats[:, i]) for i, e in enumerate(self.ucat)], -1)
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
    def __init__(self, cat: Catalog, dim: int = 64, temperature: float = 0.05, encoder: str = "mean"):
        super().__init__()
        self.item = ItemTower(cat, dim)
        self.user = UserTower(cat, dim, self.item.iid, encoder=encoder)
        self.t = temperature

    def loss(self, u, i, item_ids, log_q, extra=None, extra_log_q=None, corrected=False):
        """In-batch sampled softmax.

        u, i      : [B, D] user and positive-item embeddings; other rows' items are the negatives.
        log_q     : [B] log expected sampling count of each batch item (None = no correction).
        extra     : [M, D] embeddings of uniformly sampled items used as additional negatives
                    (mixed negative sampling, Yang et al., WWW 2020).
        corrected : treat the positive as present with probability 1 rather than as a sample
                    (Khrylchenko et al., 2025): it gets no log-Q term and leaves the denominator,
                    and each example is weighted by the detached probability of getting it wrong.
        """
        B = len(u)
        logits = u @ i.T / self.t
        if log_q is not None:
            logits = logits - log_q[None, :]
        eye = torch.eye(B, dtype=torch.bool)
        # an item can appear twice in a batch: same-item off-diagonal entries are not negatives
        dup = (item_ids[:, None] == item_ids[None, :]) & ~eye
        logits = logits.masked_fill(dup, float("-inf"))
        if extra is not None:
            ex = u @ extra.T / self.t
            if extra_log_q is not None:
                ex = ex - extra_log_q[None, :]
            logits = torch.cat([logits, ex], 1)
        if not corrected:
            return F.cross_entropy(logits, torch.arange(B))
        pos = (u * i).sum(1) / self.t                                   # no log-Q on the positive
        neg = logits.masked_fill(F.pad(eye, (0, logits.shape[1] - B)), float("-inf"))
        log_neg = torch.logsumexp(neg, 1)
        w = torch.sigmoid(log_neg - pos).detach()                       # = 1 - p(positive)
        return (w * (log_neg - pos)).sum() / w.sum().clamp(min=1e-6)

    def full_softmax_loss(self, u, all_items, item_ids):
        return F.cross_entropy(u @ all_items.T / self.t, item_ids)


def train_two_tower(cat: Catalog, train, hist_rows, epochs=3, dim=64, batch=1024, lr=2e-3,
                    logq=True, encoder="mean", temperature=0.05, uniform_negs=0, loss="sampled", seed=0, log=print):
    """loss: "sampled" (in-batch softmax, log-Q if logq=True), "corrected" (log-Q with the positive
    handled exactly) or "full" (softmax over the whole catalog; only feasible for small catalogs and
    kept as a reference point). uniform_negs > 0 adds that many uniformly sampled items per batch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    clicks = np.flatnonzero(train.is_click.values == 1)
    users = torch.as_tensor(train.user_id.values[clicks])
    items = torch.as_tensor(train.item.values[clicks])
    hist = torch.as_tensor(hist_rows[clicks])
    ucats = torch.as_tensor(cat.user_cats)
    icats = torch.as_tensor(cat.item_cats)
    freq = np.bincount(items.numpy(), minlength=cat.num_items).astype(np.float64) + 1.0
    p_item = torch.as_tensor(freq / freq.sum(), dtype=torch.float32)
    n_real = cat.num_items - 1
    all_ids = torch.arange(cat.num_items)

    model = TwoTower(cat, dim, temperature, encoder)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(users)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        model.train()
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            ue = model.user(users[b], ucats[users[b]], hist[b])
            if loss == "full":
                l = model.full_softmax_loss(ue, model.item(all_ids, icats), items[b])
            else:
                ie = model.item(items[b], icats[items[b]])
                extra = extra_lq = lq = None
                if uniform_negs:
                    ex_ids = torch.randint(1, cat.num_items, (uniform_negs,))
                    extra = model.item(ex_ids, icats[ex_ids])
                if logq:
                    # expected number of times an item enters the candidate set: batch draws follow
                    # item popularity, uniform draws are 1/N each
                    count = lambda ids: len(b) * p_item[ids] + uniform_negs / n_real
                    lq = torch.log(count(items[b]))
                    extra_lq = torch.log(count(ex_ids)) if uniform_negs else None
                l = model.loss(ue, ie, items[b], lq, extra, extra_lq, corrected=(loss == "corrected"))
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += l.item() * len(b)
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
