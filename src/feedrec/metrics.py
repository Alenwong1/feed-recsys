"""Offline metrics. All functions are plain numpy so they are easy to unit-test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc(y, p) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def gauc(users, y, p) -> float:
    """Impression-weighted mean of per-user AUC over users that have both classes.
    Vectorised Mann-Whitney form: AUC_u = (sum of positive ranks - P(P+1)/2) / (P * N)."""
    df = pd.DataFrame({"u": np.asarray(users), "y": np.asarray(y, dtype=np.float64), "p": np.asarray(p)})
    df["r"] = df.groupby("u").p.rank(method="average")
    g = df.assign(ry=df.r * df.y).groupby("u").agg(n=("y", "size"), pos=("y", "sum"), rpos=("ry", "sum"))
    g = g[(g.pos > 0) & (g.pos < g.n)]
    if g.empty:
        return float("nan")
    neg = g.n - g.pos
    a = (g.rpos - g.pos * (g.pos + 1) / 2) / (g.pos * neg)
    return float((a * g.n).sum() / g.n.sum())


def recall_at_k(ranked: np.ndarray, truth: list[set], k: int) -> float:
    """ranked: [n_users, >=k] item ids; truth: per-user set of relevant items."""
    vals = [len(set(r[:k].tolist()) & t) / len(t) for r, t in zip(ranked, truth) if t]
    return float(np.mean(vals))


def ndcg_at_k(ranked: np.ndarray, truth: list[set], k: int) -> float:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    vals = []
    for r, t in zip(ranked, truth):
        if not t:
            continue
        gains = np.fromiter((x in t for x in r[:k]), float, k)
        ideal = disc[: min(len(t), k)].sum()
        vals.append(float((gains * disc).sum() / ideal))
    return float(np.mean(vals))


def tag_coverage(ranked: np.ndarray, item_tag: np.ndarray, k: int) -> float:
    """Mean number of distinct primary tags in each user's top-k list."""
    return float(np.mean([len(set(item_tag[r[:k]].tolist())) for r in ranked]))


def replay_ctr(topk: np.ndarray, users: np.ndarray, rand_log: pd.DataFrame, label: str = "is_click"):
    """Unbiased CTR of a top-k policy, estimated on uniformly random exposures.

    Because the logging policy picked items uniformly at random, the click rate on the random
    impressions that happen to fall inside a user's top-k list is an unbiased estimate of the click
    rate that policy would get (inverse-propensity weights are constant and cancel).
    Returns (ctr, n_matched_impressions, overall random-log ctr).
    """
    pos = {u: i for i, u in enumerate(users)}
    sets = [set(r.tolist()) for r in topk]
    hit, n = 0, 0
    for u, it, y in zip(rand_log.user_id.values, rand_log.item.values, rand_log[label].values):
        i = pos.get(u)
        if i is not None and it in sets[i]:
            n += 1
            hit += y
    return (hit / n if n else float("nan")), n, float(rand_log[label].mean())
