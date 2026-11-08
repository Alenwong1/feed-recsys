# feed-recsys — a short-video feed recommender, from retrieval to serving

A two-stage recommender on [KuaiRand-Pure](https://kuairand.com/) (Kuaishou short-video logs): two-tower
retrieval with FAISS, a multi-task DIN + MMoE ranker, MMR re-ranking, and a FastAPI service backed by ONNX
Runtime. It is evaluated twice: on ordinary logged data, and on KuaiRand's **randomly exposed** videos, which
give an unbiased estimate of how a policy would do online. The two disagree, and that is the main finding.

**Business case.** Every feed (TikTok For You, Reels, Shorts, Amazon "customers also viewed") is this funnel:
pull a few hundred candidates out of the catalog, score them with a heavier model, re-order for diversity,
answer in tens of milliseconds.

## Results (CPU, 2 cores; full tables in [results/RESULTS.md](results/RESULTS.md))

**Retrieval** — 23k test users, ground truth = videos they clicked in the 17 test days that they had not clicked before.

| model | Recall@100 | Recall@500 | replay CTR@100 (unbiased) |
| --- | --- | --- | --- |
| popularity | 0.194 | 0.441 | 0.321 |
| item-item CF | 0.299 | 0.628 | 0.374 |
| two-tower, no log-Q correction | 0.110 | 0.339 | 0.279 |
| **two-tower + log-Q** | **0.310** | **0.661** | **0.381** |

* Log-Q correction (subtracting log item frequency from in-batch logits) is worth **2.8× Recall@100**: without it the model learns to avoid popular items, because they show up as negatives far more often than they should.
* The two-tower model's top-100 videos get clicked **2.16×** as often as a random video (0.381 vs 0.176) on uniformly random exposures.

**Ranking** — AUC on the biased test log vs on random exposures.

| model | click AUC (logged → random) | long-view AUC | like AUC |
| --- | --- | --- | --- |
| item CTR prior | 0.678 → 0.542 | 0.677 → 0.562 | 0.540 → 0.491 |
| LightGBM (hand-made crosses) | 0.731 → 0.667 | 0.737 → 0.690 | 0.791 → 0.704 |
| DIN + MMoE (3 tasks) | 0.730 → 0.664 | 0.736 → 0.688 | **0.804 → 0.749** |

* The popularity prior looks decent on logged data (0.68) and is near chance on random exposures (0.54): the logs already reflect what the production system chose to show.
* The multi-task model matches LightGBM on click and long view and is clearly better on the sparse like task (+0.045 AUC on random exposures), which is what sharing experts across tasks is for.

**Full pipeline** — 500 retrieved candidates per user, re-ordered.

| stage | Recall@10 on logged test data | replay CTR@100 (unbiased) |
| --- | --- | --- |
| retrieval order | **0.069** | 0.381 |
| ranker order | 0.019 | 0.372 |
| rank fusion (ranker + retrieval order) | 0.036 | **0.393** |

Offline metrics on logged data say re-ranking hurts badly. The unbiased replay says rank fusion improves the click
rate by 3.4% (about 2 standard errors). Logged recall rewards copying what the old system showed; the ranker
estimates P(click | shown), which is what the random slice measures. Shipping decisions here should come from
the unbiased metric or an A/B test, not from logged recall. The service uses rank fusion.

MMR re-ranking (λ = 0.7) raises distinct tags in the top 10 only slightly (5.04 → 5.11) at no recall cost.

**Serving** — FastAPI + ONNX Runtime + FAISS HNSW, 2 uvicorn workers on 2 CPU cores:
27 ms for a single request (1 ms retrieval, 25 ms ranking 500 candidates);
under load, **p50 68 ms, p99 110 ms at 113 requests/s** (2,000 requests, concurrency 8).

## Correctness guards

* **Time-based split with a leakage test.** The published files split on a `date` column, but timestamps overlap by about an hour at midnight on 2022-04-21; the loader cuts training at the first test event. `tests/test_leakage.py` flips labels on the last training day and checks that no earlier feature moves. It caught a real leak: the smoothing prior originally averaged labels over the whole window. It now comes from the first (warm-up) day only.
* **No future aggregates.** Item statistics are lagged by day; per-user counts are shifted so a row never sees its own label. KuaiRand's own `video_features_statistic` file is not used because it aggregates over the test period.
* **Train/serve parity.** `tests/test_serving.py` checks that the service computes exactly the same features as the offline pipeline.
* **Seen-item filtering**, ONNX export checked against PyTorch, and 404/422 handling in the API.

## Layout

```
src/feedrec/
  data.py               loading, time split, leakage-safe features, click histories
  retrieval/            popularity, item-CF, two-tower (in-batch softmax + log-Q), FAISS index
  ranking/              LightGBM baseline, DIN + MMoE ranker, ONNX export
  rerank.py             maximal marginal relevance
  metrics.py            Recall/NDCG, AUC/GAUC (vectorised), unbiased replay CTR
  pipeline.py           trains and evaluates everything, writes results/ and artifacts/
  serve/app.py          FastAPI service
scripts/loadtest.py     async load test
tests/                  13 tests on synthetic KuaiRand-shaped data (~5 s)
```

## Run

```bash
pip install -r requirements.txt
make data      # 47 MB from Zenodo
make train     # ~17 min on 2 CPU cores; writes results/RESULTS.md and artifacts/
make test
make serve     # then: curl localhost:8000/recommend/42?k=10
make loadtest
```

## Next steps

* Generative retrieval with semantic IDs (RQ-VAE over item embeddings + a small sequence model).
* Train the ranker on retrieved candidates as well as logged impressions, so it learns the candidate distribution it serves.
* Item embeddings from video covers and titles (see the companion `catalog-vision` project) for cold-start videos, using MicroLens or KuaiRand's caption file.
