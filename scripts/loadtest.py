"""Async load test against a running service. Writes latency numbers into results/metrics.json.

    python scripts/loadtest.py --url http://127.0.0.1:8000 --requests 2000 --concurrency 8
"""
import argparse
import asyncio
import json
import os
import random
import time

import httpx
import numpy as np


async def run(url, n, conc, num_users, seed):
    rnd = random.Random(seed)
    users = [rnd.randrange(num_users) for _ in range(n)]
    lat = []
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=30) as client:
        for u in users[:20]:  # warm-up
            await client.get(f"{url}/recommend/{u}")

        async def one(u):
            async with sem:
                t = time.perf_counter()
                r = await client.get(f"{url}/recommend/{u}")
                r.raise_for_status()
                lat.append((time.perf_counter() - t) * 1e3)

        t0 = time.perf_counter()
        await asyncio.gather(*(one(u) for u in users))
        wall = time.perf_counter() - t0
    lat = np.array(lat)
    return {"requests": n, "concurrency": conc, "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)),
            "qps": n / wall, "cpus": os.cpu_count()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--num-users", type=int, default=27285)
    ap.add_argument("--metrics", default="results/metrics.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = asyncio.run(run(a.url, a.requests, a.concurrency, a.num_users, a.seed))
    print(json.dumps(res, indent=2))
    if os.path.exists(a.metrics):
        M = json.load(open(a.metrics))
        M["serving"] = res
        json.dump(M, open(a.metrics, "w"), indent=2)
        from feedrec.report import write_report
        write_report(M, os.path.join(os.path.dirname(a.metrics), "RESULTS.md"))


if __name__ == "__main__":
    main()
