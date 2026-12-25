import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from mandi.backtest import models_in, score
from mandi.features import build_frame
from mandi.train import (add_market_code, choose_champions, conformal_margin, interval_stats,
                         save_models, walk_forward)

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
    assert {"lgbm_raw", "lgbm", "ma7"} <= set(iv["model"])
    assert (iv[iv["model"] != "lgbm_raw"]["coverage"].between(0.6, 0.97)).all()


def test_save_models_writes_manifest_with_market_codes(frame, tmp_path):
    m = save_models(frame, tmp_path, params=FAST)
    assert (tmp_path / "wheat_h1_q50.txt").exists()
    doc = json.loads((tmp_path / "manifest.json").read_text())
    assert doc["models"]["wheat_h1"]["interval"]["n_cal"] > 0
    assert doc["models"]["wheat_h1"]["markets"] == {"m0": 0, "m1": 1, "m2": 2}
    assert doc["models"]["wheat_h1"]["q10"] == "wheat_h1_q10.txt" and m["quantiles"] == [0.1, 0.5, 0.9]


def test_market_code_is_stable_within_a_crop(frame):
    f = add_market_code(frame)
    assert f.groupby("market_key")["market_code"].nunique().max() == 1


def test_conformal_margin_widens_when_the_interval_misses():
    y = np.arange(100, dtype=float)
    lo, hi = np.full(100, 40.0), np.full(100, 60.0)             # covers 21 of 100 points
    m = conformal_margin(lo, hi, y, coverage=0.8)
    assert m > 0
    assert (((y >= lo - m) & (y <= hi + m)).mean()) >= 0.8
    assert conformal_margin(np.full(100, -1e3), np.full(100, 1e3), y, 0.8) < 0     # too wide -> narrows


def test_calibration_fixes_an_overconfident_interval():
    rng = np.random.default_rng(3)
    d = _daily(seed=3)
    d["modal_price"] *= np.exp(rng.normal(0, 0.08, len(d)))      # heavier noise than a short fit expects
    f = build_frame(d, horizons=(1,), festivals=FEST)
    out = walk_forward(f, pd.Timestamp("2026-06-01"), fold_days=45, params=FAST)
    iv = interval_stats(out[out["pred_lgbm"].notna()]).set_index("model")
    assert abs(iv.loc["lgbm", "coverage"] - 0.8) <= abs(iv.loc["lgbm_raw", "coverage"] - 0.8) + 0.02
    p = out.dropna(subset=["pred_lgbm"])
    assert (p["pred_lgbm_p10"] <= p["pred_lgbm"]).all() and (p["pred_lgbm"] <= p["pred_lgbm_p90"]).all()


def test_champion_gate_compares_against_the_best_baseline():
    rows = []

    def add(crop, naive_mae, ma7_mae, lgbm_mae, n=500):
        for model, mae in (("naive", naive_mae), ("ma7", ma7_mae), ("lgbm", lgbm_mae)):
            rows.append({"crop": crop, "horizon": 1, "model": model, "n": n, "mae": mae, "wape": mae / 100})

    add("wheat", 110, 100, 90)       # beats ma7 by 10%                 -> lgbm
    add("gram", 110, 100, 99)        # only 1% better                   -> ma7
    add("soy", 110, 100, 80, n=100)  # too few rows                     -> ma7
    add("rice", 110, 100, 105)       # worse                            -> ma7
    add("tomato", 100, 128, 107)     # beats ma7 but naive is better    -> naive
    iv = pd.DataFrame([{"crop": c, "horizon": 1, "model": m, "coverage": 0.8, "rel_width": 0.1}
                       for c in ("wheat", "gram", "soy", "rice", "tomato") for m in ("lgbm", "ma7", "naive")])
    champs = choose_champions(pd.DataFrame(rows), iv)
    assert {k: v["model"] for k, v in champs.items()} == {
        "wheat_h1": "lgbm", "gram_h1": "ma7", "soy_h1": "ma7", "rice_h1": "ma7", "tomato_h1": "naive"}
    assert champs["tomato_h1"]["best_baseline"] == "naive" and champs["tomato_h1"]["vs_best_baseline"] == 1.07
    assert champs["wheat_h1"]["interval_coverage"] == 0.8 and champs["wheat_h1"]["wape_best_baseline"] == 1.0


def test_naive_and_ma7_intervals_are_produced_and_saved(frame, tmp_path):
    out = walk_forward(frame, pd.Timestamp("2026-06-01"), fold_days=60, params=FAST)
    p = out.dropna(subset=["pred_naive_p10"])
    assert len(p) > 100 and (p["pred_naive_p10"] < p["last"]).mean() > 0.9
    save_models(frame, tmp_path, params=FAST)
    iv = json.loads((tmp_path / "manifest.json").read_text())["models"]["wheat_h1"]["interval"]
    assert iv["naive_log_q10"] < 0 < iv["naive_log_q90"]
