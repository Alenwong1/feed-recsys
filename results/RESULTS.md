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
| two_tower_no_logq | 0.0645 | 0.1101 | 0.3385 | 0.0130 | 0.2790 (n=15,012) |
| two_tower | 0.2029 | 0.3095 | 0.6608 | 0.0576 | 0.3806 (n=13,349) |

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
| retrieval_only | 0.0685 | 0.0568 | 5.62 | 0.3806 |
| retrieve+rank | 0.0191 | 0.0175 | 5.48 | 0.3717 |
| retrieve+rank_blend | 0.0363 | 0.0328 | 5.04 | 0.3934 |
| retrieve+rank_blend+mmr | 0.0363 | 0.0328 | 5.11 | n/a |

## Serving (CPU)

2,000 requests at concurrency 8: p50 68.0 ms, p99 110.5 ms, 113 QPS on 2 CPU cores.

Total runtime: 1839 s.
