"""Train/serve skew and API behaviour."""
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from feedrec import data as D


def test_serving_features_equal_offline_features(trained, data_dir, monkeypatch):
    monkeypatch.setenv("ARTIFACTS", trained["artifacts"])
    from feedrec.serve.app import Recommender
    rec = Recommender(trained["artifacts"])
    train, _, _ = D.load_logs(data_dir)
    cat = D.load_catalog(data_dir)
    _, state = D.add_dense_features(train, cat, None, None)
    for user in (0, 7, 33):
        items = np.arange(1, cat.num_items)
        df = pd.DataFrame({"user_id": user, "item": items})
        for t in D.TASKS:
            df[t] = 0
        offline, _ = D.add_dense_features(df, cat, None, state)
        np.testing.assert_allclose(rec.dense_features(user, items), offline[D.DENSE_COLS].values, rtol=1e-5, atol=1e-6)


def test_recommend_endpoint(trained, monkeypatch):
    monkeypatch.setenv("ARTIFACTS", trained["artifacts"])
    import feedrec.serve.app as appmod
    appmod._rec = None
    with TestClient(appmod.app) as client:
        r = client.get("/recommend/3", params={"k": 5})
        assert r.status_code == 200
        body = r.json()
        assert len(body["items"]) == 5
        ids = [x["video_id"] for x in body["items"]]
        assert len(set(ids)) == 5
        seen = set((appmod.get_rec().seen.get(3, np.array([])) - 1).tolist())
        assert not seen & set(ids), "already-clicked videos must not be recommended"
        assert client.get("/recommend/999999").status_code == 404
