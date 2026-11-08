"""Maximal marginal relevance re-ranking for diversity.

score(j) = lambda * relevance(j) - (1 - lambda) * max_{i in selected} sim(i, j)
with sim = cosine between item embeddings. lambda = 1 reproduces the ranker's order.
"""
from __future__ import annotations

import numpy as np


def mmr(cands: np.ndarray, relevance: np.ndarray, item_vecs: np.ndarray, k: int, lam: float = 0.7) -> np.ndarray:
    rel = (relevance - relevance.min()) / (np.ptp(relevance) + 1e-9)
    v = item_vecs[cands]
    sim = v @ v.T
    chosen = [int(np.argmax(rel))]
    max_sim = sim[chosen[0]].copy()
    avail = np.ones(len(cands), bool)
    avail[chosen[0]] = False
    while len(chosen) < min(k, len(cands)):
        score = lam * rel - (1 - lam) * max_sim
        score[~avail] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        avail[j] = False
        max_sim = np.maximum(max_sim, sim[j])
    return cands[chosen]
