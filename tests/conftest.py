"""Synthetic KuaiRand-shaped data so the whole test suite runs in seconds without the real dataset."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from feedrec.data import USER_CAT_COLS  # noqa: E402

N_USERS, N_ITEMS = 60, 120


def _log(rng, dates, n, rand=False):
    rows = []
    for _ in range(n):
        d = dates[rng.integers(len(dates))]
        u, v = int(rng.integers(N_USERS)), int(rng.integers(N_ITEMS))
        affinity = ((u % 4) == (v % 4)) * 0.5 + 0.1
        click = int(rng.random() < affinity * (0.5 if rand else 1.0))
        base = int(pd.Timestamp(str(d), tz="Asia/Shanghai").value // 10**6)
        rows.append(dict(user_id=u, video_id=v, date=d, hourmin=1200, time_ms=base + int(rng.integers(0, 86_000_000)),
                         is_click=click, is_like=int(click and rng.random() < 0.2), is_follow=0, is_comment=0,
                         is_forward=0, is_hate=0, long_view=int(click and rng.random() < 0.6), play_time_ms=0,
                         duration_ms=0, profile_stay_time=0, comment_stay_time=0, is_profile_enter=0,
                         is_rand=int(rand), tab=1))
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("kuairand")
    train_dates = list(range(20220409, 20220422))
    test_dates = [20220422, 20220423, 20220424]
    _log(rng, train_dates, 6000).to_csv(d / "log_standard_4_08_to_4_21_pure.csv", index=False)
    _log(rng, test_dates, 1500).to_csv(d / "log_standard_4_22_to_5_08_pure.csv", index=False)
    _log(rng, test_dates, 3000, rand=True).to_csv(d / "log_random_4_22_to_5_08_pure.csv", index=False)
    users = pd.DataFrame({"user_id": range(N_USERS)})
    for c in USER_CAT_COLS:
        users[c] = rng.integers(0, 3, N_USERS)
    users.to_csv(d / "user_features_pure.csv", index=False)
    pd.DataFrame({"video_id": range(N_ITEMS), "author_id": rng.integers(0, 30, N_ITEMS),
                  "video_type": "NORMAL", "upload_type": "ShortImport",
                  "video_duration": rng.integers(5_000, 200_000, N_ITEMS).astype(float),
                  "music_type": 9.0, "tag": [str(v % 4) for v in range(N_ITEMS)]}).to_csv(d / "video_features_basic_pure.csv", index=False)
    return str(d)


@pytest.fixture(scope="session")
def trained(data_dir, tmp_path_factory):
    """Run the full pipeline once on synthetic data; tests reuse its outputs and artifacts."""
    from feedrec.pipeline import main
    out = tmp_path_factory.mktemp("results")
    art = tmp_path_factory.mktemp("artifacts")
    main(["--data", data_dir, "--out", str(out), "--artifacts", str(art),
          "--epochs-tt", "2", "--epochs-rank", "1", "--pipeline-users", "30"])
    return {"out": str(out), "artifacts": str(art), "data": data_dir}
