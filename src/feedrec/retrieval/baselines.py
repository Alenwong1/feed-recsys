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
    the sum of sim(i, j) over items i in their click history."""

    def fit(self, train, num_users, num_items):
        c = train[train.is_click == 1].drop_duplicates(["user_id", "item"])
        X = sp.csr_matrix((np.ones(len(c), np.float32), (c.user_id.values, c.item.values)),
                          shape=(num_users, num_items))
        co = (X.T @ X).toarray()
        norm = np.sqrt(np.maximum(np.diag(co), 1.0))
        self.sim = (co / norm[:, None] / norm[None, :]).astype(np.float32)
        np.fill_diagonal(self.sim, 0.0)
        self.X = X
        return self

    def recommend(self, users, seen, k, batch=2048):
        out = []
        for s in range(0, len(users), batch):
            u = users[s:s + batch]
            sc = (self.X[u] @ self.sim).astype(np.float32)
            sc = np.asarray(sc)
            _mask_seen(sc, seen[s:s + batch])
            out.append(topk(sc, k))
        return np.concatenate(out)
