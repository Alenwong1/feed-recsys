"""Loading, splitting and feature building for KuaiRand-Pure.

Time windows (fixed by the dataset):
  train  : standard feed logs 2022-04-08 .. 2022-04-21
  test   : standard feed logs 2022-04-22 .. 2022-05-08   (biased: shown by the production policy)
  random : random-exposure logs 2022-04-22 .. 2022-05-08 (unbiased: videos inserted uniformly at random)

Leakage rules enforced here (and tested in tests/test_leakage.py):
  * every feature for a training row uses only events strictly before that row's timestamp
    (daily-lagged item stats, shifted per-user cumulative sums, histories of earlier clicks);
  * test / random rows see features frozen at the end of the train window;
  * the dataset's own video_features_statistic file is NOT used: its aggregates span the test period.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOG_COLS = ["user_id", "video_id", "date", "time_ms", "is_click", "long_view", "is_like"]
TASKS = ["is_click", "long_view", "is_like"]
USER_CAT_COLS = [
    "user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author",
    "follow_user_num_range", "fans_user_num_range", "friend_user_num_range", "register_days_range",
] + [f"onehot_feat{i}" for i in range(18)]
ITEM_CAT_COLS = ["author", "tag", "video_type", "upload_type", "dur_bucket", "music_type"]
DENSE_COLS = [
    "item_ctr", "item_lv_rate", "item_like_rate", "item_log_imp",
    "user_ctr", "user_lv_rate", "user_log_imp",
    "ua_clicks", "ut_clicks",
]
HIST_LEN = 30
PAD = 0  # item index 0 is reserved for padding; real item i is stored as i + 1


@dataclass
class Catalog:
    num_users: int
    num_items: int  # including the padding slot
    user_cats: np.ndarray  # [num_users, len(USER_CAT_COLS)] int64
    item_cats: np.ndarray  # [num_items, len(ITEM_CAT_COLS)] int64 (row 0 = padding)
    user_cat_cards: list[int]
    item_cat_cards: list[int]
    item_tag: np.ndarray   # primary tag id per item (for diversity metrics), row 0 = padding


def data_dir(root: str | None = None) -> str:
    root = root or os.environ.get("KUAIRAND_DIR", "data/KuaiRand-Pure/data")
    if not os.path.isdir(root):
        raise FileNotFoundError(f"{root} not found. Run scripts/download_data.sh first.")
    return root


def load_logs(root: str | None = None):
    d = data_dir(root)
    read = lambda f: pd.read_csv(os.path.join(d, f), usecols=LOG_COLS)
    train = read("log_standard_4_08_to_4_21_pure.csv").copy()
    test = read("log_standard_4_22_to_5_08_pure.csv")
    rand = read("log_random_4_22_to_5_08_pure.csv")
    # The published files split on the `date` column, but `time_ms` overlaps by about an hour around
    # midnight on 2022-04-21. Cut train strictly before the first test/random event.
    cutoff = min(test.time_ms.min(), rand.time_ms.min())
    train = train[train.time_ms < cutoff]
    for df in (train, test, rand):
        df.sort_values(["time_ms", "user_id"], inplace=True, kind="stable")
        df.reset_index(drop=True, inplace=True)
        df["item"] = df["video_id"].astype(np.int64) + 1
    return train, test, rand


def _encode(series: pd.Series) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(series.astype(str), sort=True)
    return codes.astype(np.int64) + 1, len(uniques) + 1  # 0 = padding / unknown


def load_catalog(root: str | None = None) -> Catalog:
    d = data_dir(root)
    users = pd.read_csv(os.path.join(d, "user_features_pure.csv")).sort_values("user_id")
    vids = pd.read_csv(os.path.join(d, "video_features_basic_pure.csv")).sort_values("video_id")
    assert (users.user_id.values == np.arange(len(users))).all()
    assert (vids.video_id.values == np.arange(len(vids))).all()

    ucats, ucards = [], []
    for c in USER_CAT_COLS:
        codes, card = _encode(users[c].fillna(-1))
        ucats.append(codes)
        ucards.append(card)

    vids = vids.assign(
        author=vids.author_id,
        tag=vids.tag.fillna("none").astype(str).str.split(",").str[0],
        dur_bucket=pd.cut(vids.video_duration.fillna(-1), [-2, 0, 10e3, 30e3, 60e3, 120e3, 300e3, 1e12], labels=False),
        music_type=vids.music_type.fillna(-1),
    )
    icats, icards = [], []
    for c in ITEM_CAT_COLS:
        codes, card = _encode(vids[c])
        icats.append(np.concatenate([[0], codes]))
        icards.append(card)
    item_cats = np.stack(icats, 1)
    return Catalog(
        num_users=len(users), num_items=len(vids) + 1,
        user_cats=np.stack(ucats, 1), item_cats=item_cats,
        user_cat_cards=ucards, item_cat_cards=icards,
        item_tag=item_cats[:, ITEM_CAT_COLS.index("tag")],
    )


# ----------------------------------------------------------------------------- features

def _smoothed(num, den, prior, strength=20.0):
    return (num + prior * strength) / (den + strength)


def item_stats_daily(train: pd.DataFrame, num_items: int):
    """Item stats as of the start of each train day (only earlier days count), plus a frozen
    end-of-train table for test/random/serving. Returns (dict date -> [num_items, 4], frozen)."""
    g = train.groupby(["date", "item"])[TASKS].agg(["sum", "count"])
    dates = sorted(train.date.unique())
    prior = train.loc[train.date == dates[0], TASKS].mean().values
    cum = np.zeros((num_items, 4))  # clicks, long views, likes, impressions
    tables = {}

    def table(c):
        imp = c[:, 3]
        return np.stack([
            _smoothed(c[:, 0], imp, prior[0]), _smoothed(c[:, 1], imp, prior[1]),
            _smoothed(c[:, 2], imp, prior[2]), np.log1p(imp),
        ], 1).astype(np.float32)

    for day in dates:
        tables[day] = table(cum)
        sub = g.loc[day]
        idx = sub.index.values
        cum[idx, 0] += sub[("is_click", "sum")].values
        cum[idx, 1] += sub[("long_view", "sum")].values
        cum[idx, 2] += sub[("is_like", "sum")].values
        cum[idx, 3] += sub[("is_click", "count")].values
    return tables, table(cum)


def add_dense_features(df: pd.DataFrame, cat: Catalog, train: pd.DataFrame | None, state: dict | None):  # noqa: ARG001
    """Attach DENSE_COLS to df.

    train mode (state is None): df is the train log; features are computed from strictly earlier events
    and a frozen `state` (end-of-train aggregates) is returned for test/random/serving.
    eval mode (state given): features are looked up from the frozen state.
    """
    tags = cat.item_tag
    authors = cat.item_cats[:, ITEM_CAT_COLS.index("author")]
    df = df.copy()
    df["author"] = authors[df.item.values]
    df["tagid"] = tags[df.item.values]
    if state is None:
        # The smoothing prior must not see later labels either: take it from the first train day,
        # which only warms up the lagged statistics and is never used as a training row.
        prior = df.loc[df.date == df.date.min(), TASKS].mean().values
        daily, frozen = item_stats_daily(df, cat.num_items)
        it = np.zeros((len(df), 4), np.float32)
        for day, tab in daily.items():
            m = (df.date == day).values
            it[m] = tab[df.item.values[m]]
        # per-user cumulative counts, shifted so a row never sees its own label
        gu = df.groupby("user_id")
        prev_imp = gu.cumcount().values.astype(np.float32)
        prev_click = (gu.is_click.cumsum() - df.is_click).values
        prev_lv = (gu.long_view.cumsum() - df.long_view).values
        ua = (df.groupby(["user_id", "author"]).is_click.cumsum() - df.is_click).values
        ut = (df.groupby(["user_id", "tagid"]).is_click.cumsum() - df.is_click).values

        last = df.groupby("user_id").agg(n=("is_click", "size"), c=("is_click", "sum"), lv=("long_view", "sum"))
        user_tab = np.zeros((cat.num_users, 3), np.float32)
        user_tab[last.index.values] = np.stack([last.n.values, last.c.values, last.lv.values], 1)
        clicks = df[df.is_click == 1]
        state = {
            "item": frozen,
            "user": user_tab,
            "ua": clicks.groupby(["user_id", "author"]).size().to_dict(),
            "ut": clicks.groupby(["user_id", "tagid"]).size().to_dict(),
            "prior": prior,
        }
    else:
        it = state["item"][df.item.values]
        ut_ = state["user"][df.user_id.values]
        prev_imp, prev_click, prev_lv = ut_[:, 0], ut_[:, 1], ut_[:, 2]
        ua = np.fromiter((state["ua"].get(k, 0) for k in zip(df.user_id.values, df.author.values)), np.float32, len(df))
        ut = np.fromiter((state["ut"].get(k, 0) for k in zip(df.user_id.values, df.tagid.values)), np.float32, len(df))

    p = state["prior"]
    df["item_ctr"], df["item_lv_rate"], df["item_like_rate"], df["item_log_imp"] = it.T
    df["user_ctr"] = _smoothed(prev_click, prev_imp, p[0])
    df["user_lv_rate"] = _smoothed(prev_lv, prev_imp, p[1])
    df["user_log_imp"] = np.log1p(prev_imp)
    df["ua_clicks"] = np.log1p(ua)
    df["ut_clicks"] = np.log1p(ut)
    df[DENSE_COLS] = df[DENSE_COLS].astype(np.float32)
    return df, state


def click_histories(train: pd.DataFrame, num_users: int, hist_len: int = HIST_LEN):
    """For each train row: the user's last `hist_len` clicked items strictly before it.
    Also returns end-of-train histories per user (used for test / random / serving)."""
    rows_hist = np.zeros((len(train), hist_len), np.int64)
    final = np.zeros((num_users, hist_len), np.int64)
    order = np.lexsort((train.time_ms.values, train.user_id.values))
    u = train.user_id.values[order]
    it = train.item.values[order]
    clk = train.is_click.values[order]
    t = train.time_ms.values[order]
    bounds = np.flatnonzero(np.diff(u)) + 1
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(u)]):
        ci = np.flatnonzero(clk[s:e])            # click positions within this user's block
        c_items, c_times = it[s:e][ci], t[s:e][ci]
        # number of clicks strictly earlier than each row
        n_before = np.searchsorted(c_times, t[s:e], side="left")
        for j, n in enumerate(n_before):
            if n:
                h = c_items[max(0, n - hist_len):n][::-1]
                rows_hist[order[s + j], : len(h)] = h
        if len(c_items):
            h = c_items[-hist_len:][::-1]
            final[u[s], : len(h)] = h
    return rows_hist, final


def leakage_report(train, test, rand) -> dict:
    return {
        "train_max_time": int(train.time_ms.max()),
        "test_min_time": int(test.time_ms.min()),
        "random_min_time": int(rand.time_ms.min()),
        "ok": bool(train.time_ms.max() < min(test.time_ms.min(), rand.time_ms.min())),
    }
