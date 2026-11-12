"""Reciprocal rank fusion (Cormack et al., SIGIR 2009) of candidate lists from several retrieval channels."""
from __future__ import annotations

import numpy as np


def rrf_one(lists: list[np.ndarray], k: int, c: int = 60) -> np.ndarray:
    score: dict[int, float] = {}
    for lst in lists:
        for pos, it in enumerate(lst):
            if it > 0:
                score[int(it)] = score.get(int(it), 0.0) + 1.0 / (c + pos)
    top = sorted(score, key=score.get, reverse=True)[:k]
    return np.asarray(top, np.int64)


def rrf(a: np.ndarray, b: np.ndarray, k: int, c: int = 60) -> np.ndarray:
    """Fuse two [n_users, K] candidate matrices (0 = padding) into one [n_users, k] matrix."""
    out = np.zeros((len(a), k), np.int64)
    for r, (x, y) in enumerate(zip(a, b)):
        top = rrf_one([x, y], k, c)
        out[r, : len(top)] = top
    return out
