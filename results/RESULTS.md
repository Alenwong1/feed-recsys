# Results

Leakage check passed: **True** (every train event is earlier than every test and random-exposure event).

## Data

| split | rows | users | items | CTR |
| --- | --- | --- | --- | --- |
| train | 1,139,908 | 26,206 | 7,538 | 0.463 |
| test | 295,497 | 25,877 | 6,618 | 0.445 |
| random | 1,186,059 | 27,285 | 7,583 | 0.176 |

## Retrieval (test users, items not clicked in train)

| model | Recall@50 | Recall@100 | Recall@500 | NDCG@10 | replay CTR@100 (unbiased) |
| --- | --- | --- | --- | --- | --- |
| popularity | 0.1227 | 0.1938 | 0.4410 | 0.0387 | 0.3207 (n=14,311) |
| item_cf | 0.1994 | 0.2988 | 0.6275 | 0.0568 | 0.3737 (n=13,485) |
| item_cf_top500_neighbors | 0.1986 | 0.2961 | 0.6112 | 0.0570 | 0.3710 (n=13,531) |
| two_tower_no_logq | 0.0671 | 0.1201 | 0.4069 | 0.0118 | 0.2776 (n=15,282) |
| two_tower | 0.2158 | 0.3324 | 0.6892 | 0.0564 | 0.3794 (n=13,520) |
| two_tower+item_cf_rrf | 0.2384 | 0.3484 | 0.6833 | 0.0680 | 0.3907 (n=13,379) |

Replay CTR@100 is the click rate on randomly exposed videos that fall inside each user's top-100; the random log's overall CTR is 0.1762.

## Ranking (AUC / GAUC)

| model | split | is_click | long_view | is_like |
| --- | --- | --- | --- | --- |
| item_ctr_prior | test | 0.6781 / 0.6229 | 0.6769 / 0.6226 | 0.5403 / 0.4624 |
| item_ctr_prior | random | 0.5415 / 0.5378 | 0.5620 / 0.5541 | 0.4908 / 0.4575 |
| lightgbm | test | 0.7307 / 0.6340 | 0.7370 / 0.6473 | 0.7908 / 0.6575 |
| lightgbm | random | 0.6665 / 0.5729 | 0.6895 / 0.5977 | 0.7043 / 0.5581 |
| mmoe_din | test | 0.7302 / 0.6328 | 0.7356 / 0.6461 | 0.8044 / 0.6468 |
| mmoe_din | random | 0.6635 / 0.5701 | 0.6882 / 0.5959 | 0.7488 / 0.5486 |

`test` = biased production-policy logs; `random` = uniformly random exposures.

## Full pipeline (8,000 sampled test users)

| stage | Recall@10 | NDCG@10 | distinct tags@10 | replay CTR@100 |
| --- | --- | --- | --- | --- |
| retrieval_only | 0.0828 | 0.0680 | 5.56 | 0.3907 |
| retrieve+rank | 0.0177 | 0.0164 | 6.01 | 0.3639 |
| retrieve+rank_blend | 0.0451 | 0.0402 | 5.43 | 0.4002 |
| retrieve+rank_blend+mmr | 0.0437 | 0.0391 | 5.57 | n/a |

## Serving (CPU)

2,000 requests at concurrency 8: p50 64.0 ms, p99 96.4 ms, 121 QPS on 2 CPU cores.

Total runtime: 495 s.
