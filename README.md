# feed-recsys — a short-video feed recommender, from retrieval to serving

A two-stage recommender on [KuaiRand-Pure](https://kuairand.com/) (Kuaishou short-video logs): two retrieval
channels (two-tower embeddings in FAISS and item-to-item CF) fused by reciprocal rank, a multi-task DIN + MMoE ranker, MMR re-ranking, and a FastAPI service backed by ONNX
Runtime. It is evaluated twice: on ordinary logged data, and on KuaiRand's **randomly exposed** videos, which
give an unbiased estimate of how a policy would do online. The two disagree, and that is the main finding.

**Business case.** Every feed (TikTok For You, Reels, Shorts, Amazon "customers also viewed") is this funnel:
pull a few hundred candidates out of the catalog, score them with a heavier model, re-order for diversity,
answer in tens of milliseconds.

## Results (CPU, 2 cores; full tables in [results/RESULTS.md](results/RESULTS.md))

**Retrieval** — 23k test users, ground truth = videos they clicked in the 17 test days that they had not clicked before.

| model | Recall@100 | Recall@500 | NDCG@10 | replay CTR@100 (unbiased) |
| --- | --- | --- | --- | --- |
| popularity | 0.194 | 0.441 | 0.039 | 0.321 |
| item-item CF | 0.299 | 0.628 | 0.057 | 0.374 |
| two-tower, no log-Q correction | 0.120 | 0.407 | 0.012 | 0.278 |
| two-tower + log-Q | 0.332 | 0.689 | 0.056 | 0.379 |
| **two-tower + item-CF, reciprocal rank fusion** | **0.348** | 0.683 | **0.068** | **0.391** |

* Log-Q correction (subtracting log item frequency from in-batch logits) is worth **2.8× Recall@100**: without it the model learns to avoid popular items, because they show up as negatives far more often than they should.
* **Two channels beat either one.** The embedding channel and the item-to-item channel make different mistakes; fusing their candidate lists by reciprocal rank gives +17% Recall@100 over item-CF and +5% over the two-tower model alone, and the fused top-100 gets clicked **2.2×** as often as a random video on uniformly random exposures.

**What was tried to improve retrieval** (selected on a validation split inside the training window, days 04-20/21; the test period was not used; `results/retrieval_selection.json`, `scripts/exp_retrieval.py`):

| change | validation Recall@100 | verdict |
| --- | --- | --- |
| baseline (mean-pooled history, 3 epochs) | 0.321 | |
| transformer encoder over the click history | 0.322 | no gain at 14× the training time; dropped |
| temperature 0.03 / 0.1 | 0.314 / 0.322 | no gain |
| embedding size 128 | 0.327 | small |
| 8 epochs / 15 epochs | 0.345 / 0.347 | **kept (15)** |
| + 1,024 uniform negatives per batch (mixed negative sampling, Yang et al. 2020) | 0.342 | no gain on a 7.5k-item catalog |
| log-Q with the positive handled exactly (Khrylchenko et al. 2025) | 0.342 | no gain here |
| full softmax over the catalog (reference) | 0.344 | in-batch + log-Q already matches it |
| 15 epochs + item-CF fusion | **0.376** | **kept** |

The useful lesson is the negative one: with a small catalog and batch size 1,024, log-Q-corrected in-batch softmax
already matches the exact full softmax, so fancier negative sampling has nothing left to fix. The gains came from
training to convergence and from adding a second, different retrieval channel.

**Ranking** — AUC on the biased test log vs on random exposures.

| model | click AUC (logged → random) | long-view AUC | like AUC |
| --- | --- | --- | --- |
| item CTR prior | 0.678 → 0.542 | 0.677 → 0.562 | 0.540 → 0.491 |
| LightGBM (hand-made crosses) | 0.731 → 0.667 | 0.737 → 0.690 | 0.791 → 0.704 |
| DIN + MMoE (3 tasks) | 0.730 → 0.664 | 0.736 → 0.688 | **0.804 → 0.749** |

* The popularity prior looks decent on logged data (0.68) and is near chance on random exposures (0.54): the logs already reflect what the production system chose to show.
* The multi-task model matches LightGBM on click and long view and is clearly better on the sparse like task (+0.045 AUC on random exposures), which is what sharing experts across tasks is for.

**Full pipeline** — 500 fused candidates per user, re-ordered.

| stage | Recall@10 on logged test data | replay CTR@100 (unbiased) |
| --- | --- | --- |
| retrieval order | **0.083** | 0.391 |
| ranker order | 0.018 | 0.364 |
| rank fusion (ranker + retrieval order) | 0.045 | **0.400** |

Offline metrics on logged data say re-ranking hurts badly. The unbiased replay says rank fusion improves the click
rate by 2.4% (about 1.6 standard errors, so suggestive rather than proven). Logged recall rewards copying what the
old system showed; the ranker estimates P(click | shown), which is what the random slice measures. Shipping decisions
here should come from the unbiased metric or an A/B test, not from logged recall. The service uses rank fusion.

MMR re-ranking (λ = 0.7) raises distinct tags in the top 10 slightly (5.43 → 5.57) at a small recall cost.

**Serving** — FastAPI + ONNX Runtime + FAISS HNSW + a sparse item-to-item neighbour table, 2 uvicorn workers on 2 CPU cores:
23 ms for a single request (2.5 ms for both retrieval channels and fusion, 20.5 ms ranking 500 candidates);
under load, **p50 64 ms, p99 96 ms at 121 requests/s** (2,000 requests, concurrency 8).

## Correctness guards

* **Time-based split with a leakage test.** The published files split on a `date` column, but timestamps overlap by about an hour at midnight on 2022-04-21; the loader cuts training at the first test event. `tests/test_leakage.py` flips labels on the last training day and checks that no earlier feature moves. It caught a real leak: the smoothing prior originally averaged labels over the whole window. It now comes from the first (warm-up) day only.
* **No future aggregates.** Item statistics are lagged by day; per-user counts are shifted so a row never sees its own label. KuaiRand's own `video_features_statistic` file is not used because it aggregates over the test period.
* **Train/serve parity.** `tests/test_serving.py` checks that the service computes exactly the same features as the offline pipeline.
* **Seen-item filtering**, ONNX export checked against PyTorch, and 404/422 handling in the API.

## Layout

```
src/feedrec/
  data.py               loading, time split, leakage-safe features, click histories
  retrieval/            popularity, item-CF (dense + sparse i2i), two-tower (in-batch softmax + log-Q,
                        optional mixed negatives / corrected log-Q / transformer encoder), FAISS index, RRF fusion
  ranking/              LightGBM baseline, DIN + MMoE ranker, ONNX export
  rerank.py             maximal marginal relevance
  metrics.py            Recall/NDCG, AUC/GAUC (vectorised), unbiased replay CTR
  pipeline.py           trains and evaluates everything, writes results/ and artifacts/
  serve/app.py          FastAPI service
scripts/loadtest.py     async load test
scripts/exp_retrieval.py  retrieval model selection on a validation split
tests/                  15 tests on synthetic KuaiRand-shaped data (~5 s)
```

## Run

```bash
pip install -r requirements.txt
make data      # 47 MB from Zenodo
make train     # ~20 min on 2 CPU cores; writes results/RESULTS.md and artifacts/
make test
make serve     # then: curl localhost:8000/recommend/42?k=10
make loadtest
```

## Next steps

* Generative retrieval with semantic IDs (RQ-VAE over item embeddings + a small sequence model).
* Train the ranker on retrieved candidates as well as logged impressions, so it learns the candidate distribution it serves.
* Item embeddings from video covers and titles (see the companion `catalog-vision` project) for cold-start videos, using MicroLens or KuaiRand's caption file.
