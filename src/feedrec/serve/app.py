"""FastAPI recommendation service: user tower (ONNX) -> FAISS HNSW top-500 -> MMoE ranker (ONNX) -> MMR.

    uvicorn feedrec.serve.app:app --port 8000      (ARTIFACTS env var points at the artifact dir)
    GET /recommend/{user_id}?k=10&lam=0.7
"""
from __future__ import annotations

import os
import pickle
import time
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException

from ..data import DENSE_COLS, ITEM_CAT_COLS
from ..rerank import mmr
from ..retrieval.baselines import i2i_candidates
from ..retrieval.fusion import rrf_one
from ..retrieval.index import ItemIndex


def _smoothed(num, den, prior, strength=20.0):
    return (num + prior * strength) / (den + strength)


class Recommender:
    def __init__(self, art_dir: str, n_candidates: int = 500):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.user_tower = ort.InferenceSession(os.path.join(art_dir, "user_tower.onnx"), so, providers=["CPUExecutionProvider"])
        self.ranker = ort.InferenceSession(os.path.join(art_dir, "ranker.onnx"), so, providers=["CPUExecutionProvider"])
        self.item_vecs = np.load(os.path.join(art_dir, "item_vecs.npy"))
        self.final_hist = np.load(os.path.join(art_dir, "final_hist.npy"))
        with open(os.path.join(art_dir, "state.pkl"), "rb") as f:
            a = pickle.load(f)
        self.state, self.user_cats, self.item_cats, self.seen = a["state"], a["user_cats"], a["item_cats"], a["seen"]
        self.authors = self.item_cats[:, ITEM_CAT_COLS.index("author")]
        self.tags = a["item_tag"]
        self.i2i = a["i2i"]
        self.index = ItemIndex(self.item_vecs, "hnsw")
        self.n_candidates = n_candidates
        self.num_users = len(self.user_cats)

    def dense_features(self, user: int, items: np.ndarray) -> np.ndarray:
        """Same formulas as data.add_dense_features in eval mode (checked by tests/test_serving.py)."""
        st, p = self.state, self.state["prior"]
        it = st["item"][items]
        n, c, lv = st["user"][user]
        ua = np.fromiter((st["ua"].get((user, a), 0) for a in self.authors[items]), np.float32, len(items))
        ut = np.fromiter((st["ut"].get((user, t), 0) for t in self.tags[items]), np.float32, len(items))
        cols = [it[:, 0], it[:, 1], it[:, 2], it[:, 3],
                np.full(len(items), _smoothed(c, n, p[0])), np.full(len(items), _smoothed(lv, n, p[1])),
                np.full(len(items), np.log1p(n)), np.log1p(ua), np.log1p(ut)]
        return np.stack(cols, 1).astype(np.float32)

    def recommend(self, user: int, k: int = 10, lam: float = 0.7):
        t = {}
        t0 = time.perf_counter()
        hist = self.final_hist[user:user + 1]
        emb = self.user_tower.run(None, {"uid": np.array([user]), "ucats": self.user_cats[user:user + 1], "hist": hist})[0]
        seen = self.seen.get(user, np.array([], np.int64))
        emb_cands = self.index.search(emb, self.n_candidates, [seen])[0]
        cf_cands = i2i_candidates(self.i2i, seen, self.n_candidates)
        cands = rrf_one([emb_cands, cf_cands], self.n_candidates)    # same fusion as the offline pipeline
        t["retrieve_ms"] = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        n = len(cands)
        logits = self.ranker.run(None, {
            "item": cands, "icats": self.item_cats[cands], "ucats": np.repeat(self.user_cats[user:user + 1], n, 0),
            "hist": np.repeat(hist, n, 0), "dense": self.dense_features(user, cands)})[0]
        prob = 1 / (1 + np.exp(-logits))
        ranker = 0.5 * prob[:, 0] + 0.5 * prob[:, 1]
        # rank fusion with the retrieval order (candidates arrive in retrieval order); this is the
        # configuration that won on unbiased replay CTR offline (see results/RESULTS.md)
        score = 0.5 * ranker.argsort().argsort() / max(n - 1, 1) + 0.5 * (1.0 - np.arange(n) / max(n - 1, 1))
        t["rank_ms"] = (time.perf_counter() - t1) * 1e3

        t2 = time.perf_counter()
        top = np.argsort(-score)[:100]
        final = mmr(cands[top], score[top], self.item_vecs, k, lam)
        t["rerank_ms"] = (time.perf_counter() - t2) * 1e3
        t["total_ms"] = (time.perf_counter() - t0) * 1e3
        pos = {it: i for i, it in enumerate(cands)}
        return {"user_id": user,
                "items": [{"video_id": int(i - 1), "score": float(score[pos[i]]), "tag": int(self.tags[i])} for i in final],
                "timings": {k_: round(v, 2) for k_, v in t.items()}}


_rec: Recommender | None = None


def get_rec() -> Recommender:
    global _rec
    if _rec is None:
        _rec = Recommender(os.environ.get("ARTIFACTS", "artifacts"))
    return _rec


@asynccontextmanager
async def lifespan(_app):
    get_rec()  # load models before the first request
    yield


app = FastAPI(title="feed-recsys", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 10, lam: float = 0.7):
    rec = get_rec()
    if not 0 <= user_id < rec.num_users:
        raise HTTPException(404, "unknown user")
    if not 1 <= k <= 100:
        raise HTTPException(422, "k must be in [1, 100]")
    return rec.recommend(user_id, k, lam)
