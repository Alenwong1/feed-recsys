"""Multi-task ranker: DIN-style target attention over the user's click history, feeding a
Multi-gate Mixture-of-Experts (MMoE) with one tower per task (click, long view, like)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ..data import DENSE_COLS, PAD, TASKS, Catalog


class TargetAttention(nn.Module):
    """DIN attention: weight each history item by an MLP over [h, t, h - t, h * t]."""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, hist_emb, target_emb, mask):
        t = target_emb.unsqueeze(1).expand_as(hist_emb)
        w = self.mlp(torch.cat([hist_emb, t, hist_emb - t, hist_emb * t], -1)).squeeze(-1)
        w = w.masked_fill(~mask, -1e4)
        a = torch.softmax(w, -1) * mask.float()  # rows with empty history get all-zero weights
        return (a.unsqueeze(-1) * hist_emb).sum(1)


class MMoERanker(nn.Module):
    def __init__(self, cat: Catalog, dim=32, n_experts=4, expert_dim=128, dense_mean=None, dense_std=None):
        super().__init__()
        self.iid = nn.Embedding(cat.num_items, dim, padding_idx=PAD)
        self.icat = nn.ModuleList(nn.Embedding(c, 8) for c in cat.item_cat_cards)
        self.ucat = nn.ModuleList(nn.Embedding(c, 4) for c in cat.user_cat_cards)
        self.attn = TargetAttention(dim)
        n_dense = len(DENSE_COLS)
        self.register_buffer("dmean", torch.as_tensor(dense_mean if dense_mean is not None else np.zeros(n_dense), dtype=torch.float32))
        self.register_buffer("dstd", torch.as_tensor(dense_std if dense_std is not None else np.ones(n_dense), dtype=torch.float32))
        d_in = dim * 3 + 8 * len(cat.item_cat_cards) + 4 * len(cat.user_cat_cards) + n_dense
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, expert_dim), nn.ReLU()) for _ in range(n_experts))
        self.gates = nn.ModuleList(nn.Linear(d_in, n_experts) for _ in TASKS)
        self.towers = nn.ModuleList(nn.Sequential(nn.Linear(expert_dim, 64), nn.ReLU(), nn.Linear(64, 1)) for _ in TASKS)

    def forward(self, item, icats, ucats, hist, dense):
        """Returns logits [B, n_tasks]. All inputs are tensors; this signature is the ONNX contract."""
        t = self.iid(item)
        h = self.iid(hist)
        mask = hist != PAD
        interest = self.attn(h, t, mask)
        x = torch.cat(
            [t, interest, interest * t]
            + [e(icats[:, i]) for i, e in enumerate(self.icat)]
            + [e(ucats[:, i]) for i, e in enumerate(self.ucat)]
            + [(dense - self.dmean) / self.dstd], -1)
        ex = torch.stack([e(x) for e in self.experts], 1)            # [B, E, D]
        outs = []
        for g, tower in zip(self.gates, self.towers):
            w = torch.softmax(g(x), -1).unsqueeze(-1)                 # [B, E, 1]
            outs.append(tower((w * ex).sum(1)))
        return torch.cat(outs, -1)


def _tensors(df, cat, hist):
    return (torch.as_tensor(df.item.values), torch.as_tensor(cat.item_cats[df.item.values]),
            torch.as_tensor(cat.user_cats[df.user_id.values]), torch.as_tensor(hist),
            torch.as_tensor(df[DENSE_COLS].values, dtype=torch.float32))


@torch.no_grad()
def predict_mmoe(model, df, cat, hist, batch=8192):
    model.eval()
    item, icats, ucats, h, dense = _tensors(df, cat, hist)
    out = []
    for s in range(0, len(item), batch):
        sl = slice(s, s + batch)
        out.append(torch.sigmoid(model(item[sl], icats[sl], ucats[sl], h[sl], dense[sl])))
    p = torch.cat(out).numpy()
    return {t: p[:, i] for i, t in enumerate(TASKS)}


def train_mmoe(cat, train_df, train_hist, valid_df, valid_hist, epochs=3, batch=2048, lr=1e-3,
               task_weights=(1.0, 1.0, 1.0), seed=0, log=print):
    torch.manual_seed(seed)
    dense = train_df[DENSE_COLS].values
    model = MMoERanker(cat, dense_mean=dense.mean(0), dense_std=dense.std(0) + 1e-6)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    item, icats, ucats, h, d = _tensors(train_df, cat, train_hist)
    y = torch.as_tensor(train_df[TASKS].values, dtype=torch.float32)
    w = torch.as_tensor(task_weights)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(item))
        tot = 0.0
        for s in range(0, len(item), batch):
            b = perm[s:s + batch]
            logits = model(item[b], icats[b], ucats[b], h[b], d[b])
            loss = (F.binary_cross_entropy_with_logits(logits, y[b], reduction="none").mean(0) * w).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        p = predict_mmoe(model, valid_df, cat, valid_hist)
        aucs = {t: roc_auc_score(valid_df[t].values, p[t]) for t in TASKS}
        score = float(np.mean(list(aucs.values())))
        log(f"mmoe epoch {ep + 1}/{epochs} loss {tot / len(item):.4f} valid AUC " + " ".join(f"{k}={v:.4f}" for k, v in aucs.items()))
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model
