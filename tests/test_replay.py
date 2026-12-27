import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from mandi import replay
from mandi.features import build_frame
from mandi.predict import Forecaster
from mandi.replay import compare_arms, predict_rows, rolling_wape, run_replay, served_bands
from mandi.train import add_market_code, save_models

FAST = dict(n_estimators=40, num_leaves=7, min_child_samples=10)
SHOCK = dt.date(2023, 12, 8)
T0 = dt.date(2023, 11, 1)


def shocked_daily(seed=0, markets=("indore", "ujjain", "ratlam", "neemuch"), crop="onion", shock=True):
    """Before the shock: noisy readings around a slow level (the average is a good guide).
    After it: a high-volatility random walk (yesterday's price is the better guide)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2024-04-30")
    rows = []
    for m in markets:
        level = 2000 * np.exp(np.cumsum(rng.normal(0, 0.004, len(dates))))
        price = level * np.exp(rng.normal(0, 0.07, len(dates)))
        if shock:
            i = int((pd.Timestamp(SHOCK) - dates[0]).days)
            walk = price[i - 1] * np.exp(np.cumsum(rng.normal(0, 0.08, len(dates) - i)))
            price[i:] = walk
        keep = rng.random(len(dates)) > 0.1
        rows.append(pd.DataFrame({"commodity_key": crop, "market_key": m, "date": dates[keep],
                                  "modal_price": price[keep], "suspect_reason": ""}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def replayed():
    return run_replay(shocked_daily(), "onion", T0, dt.date(2024, 4, 30), SHOCK, check_days=7, cooldown_days=14,
                      params=FAST, min_train=100, min_holdout_rows=40)       # only 4 synthetic markets


def test_loop_detects_the_shock_and_acts_after_it_not_before(replayed):
    first = replayed["first"]
    assert first["watch"] and first["watch"] > SHOCK.isoformat()          # no false alarm before the shock
    assert (dt.date.fromisoformat(first["watch"]) - SHOCK).days < 70
    acted = [e for e in replayed["events"] if e["event"] == "retrain evaluated"]
    assert acted and acted[0]["date"] > SHOCK.isoformat()
    assert all(r["status"] in ("ok", "insufficient_data") for r in replayed["timeline"] if r["date"] <= SHOCK.isoformat())


def test_loop_changes_a_model_and_beats_the_frozen_arm_after_the_shock(replayed):
    assert any(e.get("changed") for e in replayed["events"] if e["event"] == "retrain evaluated")
    s = replayed["summary"]
    late = s["30-90 days after"]
    assert late["loop"] < late["frozen"]
    assert s["all"]["loop"] <= s["all"]["frozen"] * 1.02                  # never meaningfully worse overall
    pre = s["before shock (to shock date)"]
    assert abs(pre["loop"] - pre["frozen"]) < 1e-9                         # identical until the first change


def test_no_shock_means_no_retraining():
    r = run_replay(shocked_daily(shock=False), "onion", T0, dt.date(2024, 4, 30), None, params=FAST, min_train=100,
                   min_holdout_rows=40)
    assert not [e for e in r["events"] if e.get("changed")]
    assert r["summary"]["all"]["loop"] == pytest.approx(r["summary"]["all"]["frozen"])


def test_compare_arms_and_rolling_wape():
    f = pd.DataFrame({"as_of": pd.to_datetime(["2023-12-01", "2023-12-20"]), "p50": [110.0, 150.0],
                      "target": [100.0, 100.0], "base_naive": [100.0, 100.0],
                      "target_date": pd.to_datetime(["2023-12-02", "2023-12-21"])})
    l = f.assign(p50=[110.0, 105.0])
    s = compare_arms(f, l, SHOCK, T0)
    assert s["before shock (to shock date)"]["frozen"] == pytest.approx(0.10)
    assert s["0-30 days after"]["frozen"] == pytest.approx(0.50) and s["0-30 days after"]["loop"] == pytest.approx(0.05)
    assert rolling_wape(f).iloc[-1] == pytest.approx((10 + 50) / 200)


def test_served_bands_match_the_production_forecaster(tmp_path):
    """The replay must score the same numbers production would serve."""
    daily = shocked_daily(markets=("indore", "ujjain"))
    models = tmp_path / "models"
    full = add_market_code(build_frame(daily[daily["date"] <= "2023-12-20"], replay.HORIZONS))
    save_models(full, models, params=FAST)
    (models / "champion.json").write_text(json.dumps({"champions": {
        f"onion_h{h}": {"model": m, "best_baseline": "ma7", "vs_best_baseline": 0.9, "wape": 0.1,
                        "interval_coverage": 0.8, "n": 100} for h, m in ((1, "lgbm"), (3, "ma7"), (7, "naive"))}}))
    day = pd.Timestamp("2023-12-12")
    cut = daily[daily["date"] <= day]
    cut.to_parquet(tmp_path / "d.parquet")
    (tmp_path / "a.yaml").write_text("commodity:\n  onion: onion\nmarket:\n  {}\n")
    (tmp_path / "f.yaml").write_text("festivals:\n  diwali: [2023-11-12]\n")
    fc = Forecaster(models, tmp_path / "d.parquet", tmp_path / "a.yaml", tmp_path / "f.yaml", today=day.date())
    rows = add_market_code(build_frame(daily[daily["date"] <= "2023-12-30"], replay.HORIZONS))
    rows = rows[(rows["date"] == day) & (rows["market_key"] == "indore")]
    assert len(rows) == 3
    log = predict_rows(rows, "onion", models)
    for _, r in log.iterrows():
        f = fc.forecast("onion", "indore", int(r["horizon"]))
        assert f["model"] == r["model"]
        for k in ("p10", "p50", "p90"):
            if f["forecast"][k] is None:
                assert np.isnan(r[k])
            else:
                assert f["forecast"][k] == pytest.approx(r[k], abs=0.06)


def test_show_and_plot_render(replayed, tmp_path):
    lines = []
    replay.show(replayed, out=lines.append)
    text = "\n".join(lines)
    assert "timeline" in text and "retrain evaluated" in text and "30-90 days after" in text
    pytest.importorskip("matplotlib")
    assert replay.plot(replayed, tmp_path / "x.png") and (tmp_path / "x.png").stat().st_size > 5000
