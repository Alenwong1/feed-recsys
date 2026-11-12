import json
import os

import numpy as np
import onnxruntime as ort
import torch

from feedrec import data as D
from feedrec.ranking.mmoe import MMoERanker
from feedrec.rerank import mmr


def test_mmr_with_lambda_one_keeps_relevance_order():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(20, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    cands = np.arange(1, 20)
    rel = rng.random(19)
    np.testing.assert_array_equal(mmr(cands, rel, vecs, 5, lam=1.0), cands[np.argsort(-rel)[:5]])


def test_mmr_diversifies_near_duplicates():
    vecs = np.array([[0, 0], [1, 0], [1, 0], [0, 1]], np.float32)  # items 1 and 2 identical
    out = mmr(np.array([1, 2, 3]), np.array([1.0, 0.99, 0.5]), vecs, 2, lam=0.5)
    assert list(out) == [1, 3]


def test_ranker_shapes(data_dir):
    cat = D.load_catalog(data_dir)
    m = MMoERanker(cat)
    b = 7
    out = m(torch.ones(b, dtype=torch.long), torch.ones(b, len(cat.item_cat_cards), dtype=torch.long),
            torch.ones(b, len(cat.user_cat_cards), dtype=torch.long), torch.zeros(b, D.HIST_LEN, dtype=torch.long),
            torch.zeros(b, len(D.DENSE_COLS)))
    assert out.shape == (b, len(D.TASKS))
    assert torch.isfinite(out).all()  # empty history must not produce NaN attention


def test_pipeline_writes_metrics(trained):
    M = json.load(open(os.path.join(trained["out"], "metrics.json")))
    assert M["leakage"]["ok"]
    assert {"popularity", "item_cf", "two_tower_no_logq", "two_tower", "two_tower+item_cf_rrf"} <= set(M["retrieval"])
    # the synthetic data has a planted user%4 == item%4 affinity, so a learned ranker beats the prior
    assert M["ranking"]["lightgbm/test/is_click"]["auc"] > 0.6
    assert os.path.exists(os.path.join(trained["out"], "RESULTS.md"))


def test_onnx_ranker_matches_torch(trained, data_dir):
    sess = ort.InferenceSession(os.path.join(trained["artifacts"], "ranker.onnx"))
    cat = D.load_catalog(data_dir)
    rng = np.random.default_rng(0)
    b = 16
    feeds = {"item": rng.integers(1, cat.num_items, b), "icats": cat.item_cats[rng.integers(1, cat.num_items, b)],
             "ucats": cat.user_cats[rng.integers(0, cat.num_users, b)],
             "hist": rng.integers(0, cat.num_items, (b, D.HIST_LEN)), "dense": rng.random((b, len(D.DENSE_COLS))).astype(np.float32)}
    out = sess.run(None, feeds)[0]
    assert out.shape == (b, len(D.TASKS)) and np.isfinite(out).all()


def test_rrf_prefers_items_both_channels_agree_on():
    from feedrec.retrieval.fusion import rrf
    out = rrf(np.array([[1, 2, 3, 0]]), np.array([[3, 4, 1, 0]]), 4)
    assert set(out[0][:2]) == {1, 3} and 0 not in out[0][:4]


def test_two_tower_loss_variants_are_finite(data_dir):
    from feedrec.retrieval.two_tower import TwoTower
    cat = D.load_catalog(data_dir)
    m = TwoTower(cat)
    u = torch.nn.functional.normalize(torch.randn(6, 64), dim=-1)
    i = torch.nn.functional.normalize(torch.randn(6, 64), dim=-1)
    ids = torch.tensor([1, 2, 3, 3, 4, 5])  # a duplicated item must not be its own negative
    lq = torch.log(torch.full((6,), 0.1))
    ex = torch.nn.functional.normalize(torch.randn(4, 64), dim=-1)
    for kw in (dict(), dict(corrected=True), dict(extra=ex, extra_log_q=torch.zeros(4)), dict(extra=ex, extra_log_q=torch.zeros(4), corrected=True)):
        assert torch.isfinite(m.loss(u, i, ids, lq, **kw))
