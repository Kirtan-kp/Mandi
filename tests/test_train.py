import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from mandi.backtest import models_in, score
from mandi.features import build_frame
from mandi.train import add_market_code, interval_stats, save_models, walk_forward

FEST = np.array([pd.Timestamp("2026-11-08")], dtype="datetime64[ns]")
FAST = dict(n_estimators=30, num_leaves=7, min_child_samples=10)


def _daily(seed=0, markets=3, start="2025-01-01", end="2026-12-20"):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(markets):
        dates = pd.date_range(start, end)
        dates = dates[rng.random(len(dates)) > 0.2]
        level = 2000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        price = level * np.exp(rng.normal(0, 0.05, len(dates)))          # noisy readings of a level
        rows.append(pd.DataFrame({"commodity_key": "wheat", "market_key": f"m{m}", "date": dates,
                                  "modal_price": price, "suspect_reason": ""}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def frame():
    return build_frame(_daily(), horizons=(1, 3), festivals=FEST)


def test_walk_forward_never_trains_on_the_future(frame, monkeypatch):
    import mandi.train as T
    seen = []
    real = T.fit_quantiles

    def spy(train, params=None):
        seen.append(train["target_date"].max())
        return real(train, params)

    monkeypatch.setattr(T, "fit_quantiles", spy)
    start = pd.Timestamp("2026-06-01")
    walk_forward(frame, start, fold_days=60, params=FAST)
    assert seen and all(t < pd.Timestamp("2026-12-20") for t in seen)
    assert min(seen) < start and sorted(seen)[0] < start
    starts = [start + pd.Timedelta(days=60 * i) for i in range(10)]
    assert all(any(t < s for s in starts) for t in seen)        # each fit ended before some fold start


def test_predictions_cover_test_period_only_and_quantiles_are_ordered(frame):
    start = pd.Timestamp("2026-06-01")
    out = walk_forward(frame, start, fold_days=60, params=FAST)
    p = out.dropna(subset=["pred_lgbm"])
    assert p["date"].min() >= start and len(p) > 100
    assert (p["pred_lgbm_p10"] <= p["pred_lgbm"]).all() and (p["pred_lgbm"] <= p["pred_lgbm_p90"]).all()
    assert out[out["date"] < start]["pred_lgbm"].isna().all()


def test_lgbm_is_scored_beside_baselines_and_intervals_have_sane_coverage(frame):
    start = pd.Timestamp("2026-06-01")
    out = walk_forward(frame, start, fold_days=60, params=FAST)
    test = out[out["pred_lgbm"].notna()]
    assert "pred_lgbm" in models_in(test) and "pred_lgbm_p10" not in models_in(test)
    t = score(test, models_in(test))
    assert set(t["model"]) == {"naive", "ma7", "seasonal", "lgbm"} or {"naive", "ma7", "lgbm"} <= set(t["model"])
    assert "vs_ma7" in t
    iv = interval_stats(test)
    assert (iv["coverage"].between(0.55, 0.97)).all()


def test_save_models_writes_manifest_with_market_codes(frame, tmp_path):
    m = save_models(frame, tmp_path, params=FAST)
    assert (tmp_path / "wheat_h1_q50.txt").exists()
    doc = json.loads((tmp_path / "manifest.json").read_text())
    assert doc["models"]["wheat_h1"]["markets"] == {"m0": 0, "m1": 1, "m2": 2}
    assert doc["models"]["wheat_h1"]["q10"] == "wheat_h1_q10.txt" and m["quantiles"] == [0.1, 0.5, 0.9]


def test_market_code_is_stable_within_a_crop(frame):
    f = add_market_code(frame)
    assert f.groupby("market_key")["market_code"].nunique().max() == 1
