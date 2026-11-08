"""Features must only use the past."""
import numpy as np

from feedrec import data as D


def test_split_is_strictly_time_ordered(data_dir):
    train, test, rand = D.load_logs(data_dir)
    assert D.leakage_report(train, test, rand)["ok"]


def test_row_features_ignore_own_label_and_future(data_dir):
    train, _, _ = D.load_logs(data_dir)
    cat = D.load_catalog(data_dir)
    base, _ = D.add_dense_features(train, cat, None, None)
    # flip every label on the last day: features of earlier days must not move,
    # and per-user cumulative features of a row must not depend on that row's own label
    flipped = train.copy()
    last_day = flipped.date == flipped.date.max()
    for t in D.TASKS:
        flipped.loc[last_day, t] = 1 - flipped.loc[last_day, t]
    f2, _ = D.add_dense_features(flipped, cat, None, None)
    early = ~last_day.values
    item_user_cols = ["item_ctr", "item_lv_rate", "item_like_rate", "item_log_imp", "user_ctr", "user_lv_rate", "ua_clicks", "ut_clicks"]
    np.testing.assert_allclose(base.loc[early, item_user_cols].values, f2.loc[early, item_user_cols].values, rtol=0, atol=1e-6)
    # item stats on the last day come only from earlier days, so flipping last-day labels cannot change them
    np.testing.assert_allclose(base.loc[~early, "item_ctr"].values, f2.loc[~early, "item_ctr"].values, atol=1e-6)


def test_histories_contain_only_earlier_clicks(data_dir):
    train, _, _ = D.load_logs(data_dir)
    cat = D.load_catalog(data_dir)
    hist, final = D.click_histories(train, cat.num_users)
    rng = np.random.default_rng(0)
    for r in rng.choice(len(train), 200, replace=False):
        u, t = train.user_id.iat[r], train.time_ms.iat[r]
        earlier = train[(train.user_id == u) & (train.time_ms < t) & (train.is_click == 1)].sort_values("time_ms")
        expect = earlier.item.values[::-1][: D.HIST_LEN]
        got = hist[r][hist[r] > 0]
        np.testing.assert_array_equal(got, expect)
