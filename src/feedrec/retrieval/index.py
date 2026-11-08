"""FAISS index over item embeddings (inner product on L2-normalised vectors = cosine)."""
from __future__ import annotations

import faiss
import numpy as np


class ItemIndex:
    def __init__(self, item_vecs: np.ndarray, kind: str = "hnsw", m: int = 32):
        self.dim = item_vecs.shape[1]
        vecs = np.ascontiguousarray(item_vecs[1:], dtype=np.float32)  # skip padding row
        if kind == "flat":
            self.index = faiss.IndexFlatIP(self.dim)
        else:
            self.index = faiss.IndexHNSWFlat(self.dim, m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = 256
        self.index.add(vecs)

    def search(self, user_vecs: np.ndarray, k: int, seen: list[np.ndarray] | None = None):
        """Top-k item ids (1-based, as in the rest of the code), skipping items in `seen`."""
        extra = max((len(x) for x in seen), default=0) if seen is not None else 0
        _, idx = self.index.search(np.ascontiguousarray(user_vecs, dtype=np.float32), min(k + extra, self.index.ntotal))
        idx = idx + 1
        if seen is None:
            return idx[:, :k]
        out = np.zeros((len(idx), k), np.int64)
        for r, (row, s) in enumerate(zip(idx, seen)):
            keep = row[(row > 0) & ~np.isin(row, s)][:k]
            out[r, : len(keep)] = keep
        return out
