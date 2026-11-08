"""LightGBM ranking baseline: one binary model per task on tabular features."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from ..data import DENSE_COLS, ITEM_CAT_COLS, TASKS


def gbdt_matrix(df, cat):
    item_c = cat.item_cats[df.item.values][:, [ITEM_CAT_COLS.index(c) for c in ("tag", "video_type", "upload_type", "dur_bucket")]]
    user_c = cat.user_cats[df.user_id.values][:, :8]
    return np.hstack([df[DENSE_COLS].values, item_c, user_c]).astype(np.float32)


def train_gbdt(train_df, valid_df, cat, rounds=400, log=print):
    Xtr, Xva = gbdt_matrix(train_df, cat), gbdt_matrix(valid_df, cat)
    n_dense = len(DENSE_COLS)
    cats = list(range(n_dense, Xtr.shape[1]))
    models = {}
    for task in TASKS:
        params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=2)
        dtr = lgb.Dataset(Xtr, train_df[task].values, categorical_feature=cats)
        dva = lgb.Dataset(Xva, valid_df[task].values, categorical_feature=cats, reference=dtr)
        m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
        log(f"lightgbm {task}: best iteration {m.best_iteration}")
        models[task] = m
    return models


def predict_gbdt(models, df, cat):
    X = gbdt_matrix(df, cat)
    return {t: m.predict(X, num_iteration=m.best_iteration) for t, m in models.items()}
