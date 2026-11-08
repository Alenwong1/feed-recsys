"""Render metrics.json as a markdown results page."""
from __future__ import annotations

import json
import sys

from .data import TASKS


def _f(x, d=4):
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def write_report(M: dict, path: str):
    L = ["# Results", "", f"Leakage check passed: **{M['leakage']['ok']}** "
         "(every train event is earlier than every test and random-exposure event).", ""]
    L += ["## Data", "", "| split | rows | users | items | CTR |", "| --- | --- | --- | --- | --- |"]
    for k, v in M["data"].items():
        L.append(f"| {k} | {v['rows']:,} | {v['users']:,} | {v['items']:,} | {v['ctr']:.3f} |")
    L += ["", "## Retrieval (test users, items not clicked in train)", "",
          "| model | Recall@50 | Recall@100 | Recall@500 | NDCG@10 | replay CTR@100 (unbiased) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for k, v in M["retrieval"].items():
        L.append(f"| {k} | {_f(v['recall@50'])} | {_f(v['recall@100'])} | {_f(v['recall@500'])} | {_f(v['ndcg@10'])} | "
                 f"{_f(v['replay_ctr@100'])} (n={v['replay_n@100']:,}) |")
    base = next(iter(M["retrieval"].values()))["random_log_ctr"]
    L += ["", f"Replay CTR@100 is the click rate on randomly exposed videos that fall inside each user's top-100; "
          f"the random log's overall CTR is {base:.4f}.", ""]
    L += ["## Ranking (AUC / GAUC)", "", "| model | split | " + " | ".join(TASKS) + " |", "| --- | --- | " + " | ".join("---" for _ in TASKS) + " |"]
    models = sorted({k.split("/")[0] for k in M["ranking"]}, key=lambda m: ["item_ctr_prior", "lightgbm", "mmoe_din"].index(m))
    for m in models:
        for split in ("test", "random"):
            cells = [f"{_f(M['ranking'][f'{m}/{split}/{t}']['auc'])} / {_f(M['ranking'][f'{m}/{split}/{t}']['gauc'])}" for t in TASKS]
            L.append(f"| {m} | {split} | " + " | ".join(cells) + " |")
    L += ["", "`test` = biased production-policy logs; `random` = uniformly random exposures.", ""]
    L += [f"## Full pipeline ({M['pipeline_users']:,} sampled test users)", "",
          "| stage | Recall@10 | NDCG@10 | distinct tags@10 | replay CTR@100 |", "| --- | --- | --- | --- | --- |"]
    for k, v in M["pipeline"].items():
        L.append(f"| {k} | {_f(v['recall@10'])} | {_f(v['ndcg@10'])} | {_f(v['distinct_tags@10'], 2)} | {_f(v.get('replay_ctr@100'))} |")
    if "serving" in M:
        s = M["serving"]
        L += ["", "## Serving (CPU)", "", f"{s['requests']:,} requests at concurrency {s['concurrency']}: "
              f"p50 {s['p50_ms']:.1f} ms, p99 {s['p99_ms']:.1f} ms, {s['qps']:.0f} QPS on {s['cpus']} CPU cores."]
    L += ["", f"Total runtime: {M.get('runtime_s', 0):.0f} s.", ""]
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    M = json.load(open(sys.argv[1]))
    write_report(M, sys.argv[2])
