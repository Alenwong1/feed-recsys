import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from feedrec.metrics import gauc, ndcg_at_k, recall_at_k, replay_ctr


def test_recall_and_ndcg_perfect_and_empty():
    ranked = np.array([[1, 2, 3], [4, 5, 6]])
    truth = [{1, 2}, {9}]
    assert recall_at_k(ranked, truth, 3) == 0.5
    assert ndcg_at_k(np.array([[1, 2, 3]]), [{1, 2}], 3) == 1.0
    assert ndcg_at_k(np.array([[3, 1, 2]]), [{1, 2}], 3) < 1.0


def test_gauc_matches_per_user_sklearn():
    rng = np.random.default_rng(1)
    u, y = rng.integers(0, 40, 3000), rng.integers(0, 2, 3000)
    p = rng.random(3000) + 0.4 * y
    p[::5] = 0.5  # ties
    df = pd.DataFrame(dict(u=u, y=y, p=p))
    num = den = 0.0
    for _, g in df.groupby("u"):
        if g.y.nunique() == 2:
            num += roc_auc_score(g.y, g.p) * len(g)
            den += len(g)
    assert abs(gauc(u, y, p) - num / den) < 1e-12


def test_replay_ctr_counts_only_inside_topk():
    log = pd.DataFrame({"user_id": [0, 0, 1, 1], "item": [5, 6, 5, 7], "is_click": [1, 0, 0, 1]})
    ctr, n, base = replay_ctr(np.array([[5], [7]]), np.array([0, 1]), log)
    assert (ctr, n, base) == (1.0, 2, 0.5)
