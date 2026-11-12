"""Retrieval baselines: global popularity and item-to-item collaborative filtering."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _mask_seen(scores: np.ndarray, seen: list[np.ndarray]):
    for i, s in enumerate(seen):
        scores[i, s] = -np.inf
    scores[:, 0] = -np.inf  # padding slot


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, 1).argsort(1)[:, ::-1]
    return np.take_along_axis(part, order, 1)


class Popularity:
    def fit(self, train, num_items):
        clicks = train[train.is_click == 1]
        self.score = np.bincount(clicks.item.values, minlength=num_items).astype(np.float32)
        return self

    def recommend(self, users, seen, k):
        s = np.tile(self.score, (len(users), 1))
        _mask_seen(s, seen)
        return topk(s, k)


class ItemCF:
    """Cosine item-item similarity on the user x item click matrix; a user's score for item j is
    the sum of sim(i, j) over items i in their click history.

    neighbors=None keeps the dense similarity matrix (baseline). neighbors=k keeps each item's k
    most similar items in a sparse matrix, which is what a production "i2i" channel stores and
    what the service loads (`sim` is then a scipy CSR matrix)."""

    def __init__(self, neighbors: int | None = None):
        self.neighbors = neighbors

    def fit(self, train, num_users, num_items):
        c = train[train.is_click == 1].drop_duplicates(["user_id", "item"])
        X = sp.csr_matrix((np.ones(len(c), np.float32), (c.user_id.values, c.item.values)),
                          shape=(num_users, num_items))
        co = (X.T @ X).toarray()
        norm = np.sqrt(np.maximum(np.diag(co), 1.0))
        sim = (co / norm[:, None] / norm[None, :]).astype(np.float32)
        np.fill_diagonal(sim, 0.0)
        if self.neighbors:
            k = min(self.neighbors, num_items - 1)
            cols = np.argpartition(-sim, k, axis=1)[:, :k]
            rows = np.repeat(np.arange(num_items), k)
            sim = sp.csr_matrix((np.take_along_axis(sim, cols, 1).ravel(), (rows, cols.ravel())), shape=sim.shape)
            sim.eliminate_zeros()
        self.sim = sim
        self.X = X
        return self

    def recommend(self, users, seen, k, batch=2048):
        out = []
        for s in range(0, len(users), batch):
            u = users[s:s + batch]
            sc = self.X[u] @ self.sim
            sc = np.asarray(sc.toarray() if sp.issparse(sc) else sc, dtype=np.float32)
            _mask_seen(sc, seen[s:s + batch])
            out.append(topk(sc, k))
        return np.concatenate(out)


def i2i_candidates(sim, seen_items: np.ndarray, k: int) -> np.ndarray:
    """Single-user item-CF candidates from a sparse neighbour matrix (used by the service)."""
    if len(seen_items) == 0:
        return np.zeros(0, np.int64)
    sc = np.asarray(sim[seen_items].sum(0)).ravel()
    sc[seen_items] = 0.0
    sc[0] = 0.0
    k = min(k, int((sc > 0).sum()))
    top = np.argpartition(-sc, k - 1)[:k] if k else np.zeros(0, np.int64)
    return top[np.argsort(-sc[top])]
