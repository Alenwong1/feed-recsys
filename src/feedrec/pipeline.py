"""End-to-end training and offline evaluation. Usage:

    python -m feedrec.pipeline --out results --artifacts artifacts

Writes results/metrics.json, results/RESULTS.md and serving artifacts.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

from . import data as D
from .metrics import auc, gauc, ndcg_at_k, recall_at_k, replay_ctr, tag_coverage
from .ranking.export import export_ranker, export_user_tower
from .ranking.gbdt import predict_gbdt, train_gbdt
from .ranking.mmoe import predict_mmoe, train_mmoe
from .rerank import mmr
from .retrieval.baselines import ItemCF, Popularity
from .retrieval.fusion import rrf
from .retrieval.index import ItemIndex
from .retrieval.two_tower import item_embeddings, train_two_tower, user_embeddings

WARMUP_UNTIL = 20220411  # first train days only warm up the lagged item statistics
VALID_FROM = 20220420  # last two train days are the early-stopping split


def combined_score(p):
    return 0.5 * p["is_click"] + 0.5 * p["long_view"]


def score_candidates(mm, users, cands, state, cat, final_hist, chunk=1500):
    """Ranker scores for a [n_users, K] candidate matrix, computed in user chunks to bound memory.
    Padding candidates (id 0) get -inf."""
    out = np.full(cands.shape, -np.inf, np.float32)
    for s in range(0, len(users), chunk):
        u, c = users[s:s + chunk], cands[s:s + chunk]
        df = pd.DataFrame({"user_id": np.repeat(u, c.shape[1]), "item": c.reshape(-1)})
        for t in D.TASKS:
            df[t] = 0
        df, _ = D.add_dense_features(df, cat, None, state)
        sc = combined_score(predict_mmoe(mm, df, cat, final_hist[df.user_id.values])).reshape(c.shape)
        out[s:s + chunk] = np.where(c > 0, sc, -np.inf)
    return out


def blend_with_retrieval(scores, w=0.5):
    """Rank fusion: average of the ranker's within-user percentile and the retrieval-order percentile.
    Candidates arrive in retrieval order, so column j has retrieval percentile 1 - j/K."""
    k = scores.shape[1]
    rank_pct = scores.argsort(1).argsort(1) / (k - 1)
    retr_pct = 1.0 - np.arange(k) / (k - 1)
    return np.where(np.isfinite(scores), w * rank_pct + (1 - w) * retr_pct[None, :], -np.inf)


def rerank_topn(cands, scores, n=100):
    order = np.argsort(-scores, axis=1)[:, :n]
    return np.take_along_axis(cands, order, 1), np.take_along_axis(scores, order, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--epochs-tt", type=int, default=15)
    ap.add_argument("--epochs-rank", type=int, default=3)
    ap.add_argument("--pipeline-users", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--i2i-neighbors", type=int, default=100)
    ap.add_argument("--reuse", action="store_true", help="load saved two-tower / MMoE checkpoints instead of retraining")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.artifacts, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 2)
    logf = open(os.path.join(args.out, "run.log"), "w")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    M: dict = {}
    train, test, rand = D.load_logs(args.data)
    cat = D.load_catalog(args.data)
    M["leakage"] = D.leakage_report(train, test, rand)
    M["data"] = {k: {"rows": len(v), "users": int(v.user_id.nunique()), "items": int(v.item.nunique()),
                     "ctr": float(v.is_click.mean())} for k, v in [("train", train), ("test", test), ("random", rand)]}
    log(f"loaded: {M['data']}")

    hist_rows, final_hist = D.click_histories(train, cat.num_users)
    train_f, state = D.add_dense_features(train, cat, None, None)
    test_f, _ = D.add_dense_features(test, cat, train, state)
    rand_f, _ = D.add_dense_features(rand, cat, train, state)
    log("features built")

    # ------------------------------------------------------------------ retrieval
    seen_map = train[train.is_click == 1].groupby("user_id").item.apply(lambda s: np.unique(s.values)).to_dict()
    tc = test[test.is_click == 1]
    truth_map = tc.groupby("user_id").item.apply(set).to_dict()
    eval_users = np.array(sorted(u for u in truth_map if truth_map[u] - set(seen_map.get(u, []))))
    truth = [truth_map[u] - set(seen_map.get(u, [])) for u in eval_users]
    seen = [seen_map.get(u, np.array([], np.int64)) for u in eval_users]
    rand_users = np.array(sorted(rand.user_id.unique()))
    rand_seen = [seen_map.get(u, np.array([], np.int64)) for u in rand_users]
    K = min(500, cat.num_items - 2)
    retr = {}

    def score_retrieval(name, ranked, ranked_rand):
        r = {f"recall@{k}": recall_at_k(ranked, truth, k) for k in (50, 100, 500)}
        r["ndcg@10"] = ndcg_at_k(ranked, truth, 10)
        ctr, n, base = replay_ctr(ranked_rand[:, :100], rand_users, rand)
        r.update({"replay_ctr@100": ctr, "replay_n@100": n, "random_log_ctr": base})
        retr[name] = r
        log(f"retrieval {name}: " + json.dumps({k: round(v, 4) for k, v in r.items()}))

    pop = Popularity().fit(train, cat.num_items)
    score_retrieval("popularity", pop.recommend(eval_users, seen, K), pop.recommend(rand_users, rand_seen, K))
    icf = ItemCF().fit(train, cat.num_users, cat.num_items)
    score_retrieval("item_cf", icf.recommend(eval_users, seen, K), icf.recommend(rand_users, rand_seen, K))
    del icf
    i2i = ItemCF(neighbors=args.i2i_neighbors).fit(train, cat.num_users, cat.num_items)  # sparse channel, also served
    cf_ranked, cf_rand = i2i.recommend(eval_users, seen, K), i2i.recommend(rand_users, rand_seen, K)
    score_retrieval(f"item_cf_top{args.i2i_neighbors}_neighbors", cf_ranked, cf_rand)

    tt_models = {}
    for name, logq in [("two_tower_no_logq", False), ("two_tower", True)]:
        ck = os.path.join(args.artifacts, f"{name}.pt")
        if args.reuse and os.path.exists(ck):
            m = torch.load(ck, weights_only=False)
            log(f"loaded {ck}")
        else:
            m = train_two_tower(cat, train, hist_rows, epochs=args.epochs_tt, logq=logq, seed=args.seed, log=log)
            torch.save(m, ck)
        ivec = item_embeddings(m, cat)
        index = ItemIndex(ivec, "hnsw")
        ranked = index.search(user_embeddings(m, cat, eval_users, final_hist), K, seen)
        ranked_rand = index.search(user_embeddings(m, cat, rand_users, final_hist), K, rand_seen)
        score_retrieval(name, ranked, ranked_rand)
        tt_models[name] = (m, ivec, index, ranked, ranked_rand)
    tt, ivec, index, tt_ranked, tt_rand = tt_models["two_tower"]
    # two retrieval channels (embedding + item-to-item), fused by reciprocal rank
    fused, fused_rand = rrf(tt_ranked, cf_ranked, K), rrf(tt_rand, cf_rand, K)
    score_retrieval("two_tower+item_cf_rrf", fused, fused_rand)
    M["retrieval"] = retr

    # ------------------------------------------------------------------ ranking
    fit_m = ((train_f.date >= WARMUP_UNTIL) & (train_f.date < VALID_FROM)).values
    val_m = (train_f.date >= VALID_FROM).values
    fit_df, val_df = train_f[fit_m], train_f[val_m]
    log(f"ranker rows: fit {len(fit_df):,}, valid {len(val_df):,}")
    gb = train_gbdt(fit_df, val_df, cat, log=log)
    ck = os.path.join(args.artifacts, "mmoe.pt")
    if args.reuse and os.path.exists(ck):
        mm = torch.load(ck, weights_only=False)
        log(f"loaded {ck}")
    else:
        mm = train_mmoe(cat, fit_df, hist_rows[fit_m], val_df, hist_rows[val_m], epochs=args.epochs_rank, seed=args.seed, log=log)
        torch.save(mm, ck)
    test_hist, rand_hist = final_hist[test_f.user_id.values], final_hist[rand_f.user_id.values]
    rank = {}
    preds = {
        "item_ctr_prior": {"test": {t: test_f.item_ctr.values for t in D.TASKS}, "random": {t: rand_f.item_ctr.values for t in D.TASKS}},
        "lightgbm": {"test": predict_gbdt(gb, test_f, cat), "random": predict_gbdt(gb, rand_f, cat)},
        "mmoe_din": {"test": predict_mmoe(mm, test_f, cat, test_hist), "random": predict_mmoe(mm, rand_f, cat, rand_hist)},
    }
    for model_name, by_split in preds.items():
        for split, df in [("test", test_f), ("random", rand_f)]:
            for t in D.TASKS:
                p = by_split[split][t]
                rank[f"{model_name}/{split}/{t}"] = {"auc": auc(df[t].values, p), "gauc": gauc(df.user_id.values, df[t].values, p)}
            log(f"ranking {model_name} on {split}: " + " ".join(
                f"{t}:auc={rank[f'{model_name}/{split}/{t}']['auc']:.4f},gauc={rank[f'{model_name}/{split}/{t}']['gauc']:.4f}" for t in D.TASKS))
    M["ranking"] = rank

    # ------------------------------------------------------------------ full pipeline on a user sample
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(eval_users), min(args.pipeline_users, len(eval_users)), replace=False))
    pu = eval_users[pick]
    ptruth = [truth[i] for i in pick]
    pseen = [seen[i] for i in pick]
    cands = fused[pick]
    psc = score_candidates(mm, pu, cands, state, cat, final_hist)
    ranked_arr, _ = rerank_topn(cands, psc)
    blend_arr, blend_sc = rerank_topn(cands, blend_with_retrieval(psc))
    mmr_arr = np.stack([mmr(c[c > 0], s_[c > 0], ivec, 10, lam=0.7) for c, s_ in zip(blend_arr, blend_sc)])
    pipe = {}
    for name, arr in [("retrieval_only", cands[:, :100]), ("retrieve+rank", ranked_arr),
                      ("retrieve+rank_blend", blend_arr), ("retrieve+rank_blend+mmr", mmr_arr)]:
        pipe[name] = {"recall@10": recall_at_k(arr, ptruth, 10), "ndcg@10": ndcg_at_k(arr, ptruth, 10),
                      "distinct_tags@10": tag_coverage(arr, cat.item_tag, 10)}
        log(f"pipeline {name}: " + json.dumps({k: round(v, 4) for k, v in pipe[name].items()}))
    # unbiased replay of ranked top-100 vs retrieval top-100, on all random-log users
    rc = fused_rand
    rsc = score_candidates(mm, rand_users, rc, state, cat, final_hist)
    rtop, _ = rerank_topn(rc, rsc)
    rblend, _ = rerank_topn(rc, blend_with_retrieval(rsc))
    for name, arr in [("retrieval_only", rc[:, :100]), ("retrieve+rank", rtop), ("retrieve+rank_blend", rblend)]:
        ctr, n, base = replay_ctr(arr, rand_users, rand)
        pipe[name]["replay_ctr@100"] = ctr
        pipe[name]["replay_n@100"] = n
        log(f"pipeline replay {name}: ctr@100={ctr:.4f} (n={n}, random-log ctr={base:.4f})")
    M["pipeline"] = pipe
    M["pipeline_users"] = int(len(pu))

    # ------------------------------------------------------------------ serving artifacts
    export_ranker(mm, cat, os.path.join(args.artifacts, "ranker.onnx"))
    export_user_tower(tt, cat, os.path.join(args.artifacts, "user_tower.onnx"))
    np.save(os.path.join(args.artifacts, "item_vecs.npy"), ivec)
    np.save(os.path.join(args.artifacts, "final_hist.npy"), final_hist)
    with open(os.path.join(args.artifacts, "state.pkl"), "wb") as f:
        pickle.dump({"state": state, "user_cats": cat.user_cats, "item_cats": cat.item_cats,
                     "item_tag": cat.item_tag, "seen": seen_map, "i2i": i2i.sim}, f)
    log("exported serving artifacts")

    M["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(M, f, indent=2)
    from .report import write_report
    write_report(M, os.path.join(args.out, "RESULTS.md"))
    log("done")


if __name__ == "__main__":
    main()
