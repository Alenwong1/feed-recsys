"""Model selection for retrieval on a validation split carved out of the training window
(train on clicks before 2022-04-20, validate on clicks of 04-20 and 04-21). The test period is not touched.

    PYTHONPATH=src python scripts/exp_retrieval.py
"""
import json
import sys
import time

import numpy as np
import torch

from feedrec import data as D
from feedrec.metrics import ndcg_at_k, recall_at_k
from feedrec.retrieval.baselines import ItemCF
from feedrec.retrieval.fusion import rrf
from feedrec.retrieval.index import ItemIndex
from feedrec.retrieval.two_tower import item_embeddings, train_two_tower, user_embeddings

VALID_FROM = 20220420
torch.set_num_threads(2)
train, _, _ = D.load_logs()
cat = D.load_catalog()
fit = train[train.date < VALID_FROM].reset_index(drop=True)
val = train[train.date >= VALID_FROM]
hist_rows, final_hist = D.click_histories(fit, cat.num_users)
seen_map = fit[fit.is_click == 1].groupby("user_id").item.apply(lambda s: np.unique(s.values)).to_dict()
truth_map = val[val.is_click == 1].groupby("user_id").item.apply(set).to_dict()
users = np.array(sorted(u for u in truth_map if truth_map[u] - set(seen_map.get(u, []))))
truth = [truth_map[u] - set(seen_map.get(u, [])) for u in users]
seen = [seen_map.get(u, np.array([], np.int64)) for u in users]
print(f"fit clicks {int(fit.is_click.sum()):,}, validation users {len(users):,}", flush=True)


def score(ranked):
    return {"recall@50": recall_at_k(ranked, truth, 50), "recall@100": recall_at_k(ranked, truth, 100),
            "recall@500": recall_at_k(ranked, truth, 500), "ndcg@10": ndcg_at_k(ranked, truth, 10)}


cf_ranked = ItemCF().fit(fit, cat.num_users, cat.num_items).recommend(users, seen, 500)
res = {"item_cf": score(cf_ranked)}
print("item_cf", res["item_cf"], flush=True)
configs = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [
    {"name": "mean_3ep", "encoder": "mean", "epochs": 3},
    {"name": "transformer_3ep", "encoder": "transformer", "epochs": 3},
    {"name": "transformer_6ep", "encoder": "transformer", "epochs": 6},
    {"name": "mean_6ep", "encoder": "mean", "epochs": 6},
]
for c in configs:
    t = time.time()
    kw = {k: v for k, v in c.items() if k != "name"}
    m = train_two_tower(cat, fit, hist_rows, log=lambda *_: None, **kw)
    ranked = ItemIndex(item_embeddings(m, cat), "flat").search(user_embeddings(m, cat, users, final_hist), 500, seen)
    res[c["name"]] = score(ranked) | {"train_s": round(time.time() - t)}
    res[c["name"] + "+item_cf_rrf"] = score(rrf(ranked, cf_ranked, 500))
    print(c["name"] + "+item_cf_rrf", {k: round(v, 4) for k, v in res[c["name"] + "+item_cf_rrf"].items()}, flush=True)
    print(c["name"], {k: round(v, 4) for k, v in res[c["name"]].items()}, flush=True)
    json.dump(res, open(sys.argv[2] if len(sys.argv) > 2 else "results/retrieval_selection.json", "w"), indent=2)
