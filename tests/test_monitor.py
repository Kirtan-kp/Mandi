import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from mandi import monitor
from mandi.monitor import assess, drift, evaluate, live_metrics, load_predictions, psi, render_metrics, run_monitor

TODAY = dt.date(2026, 12, 26)
TH = monitor.THRESHOLDS
W = 60                                   # one market only, so use a window long enough for min_n


def _daily(days=400, seed=0, crop="onion", market="indore", level=2000.0, vol=0.02, shift_last=0.0, iid=False):
    """Random-walk prices; iid=True gives noisy readings around a level (so 'last price' is a poor forecast)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(TODAY) - pd.Timedelta(days=1), periods=days)
    steps = rng.normal(0, vol, days)
    p = level * np.exp(steps if iid else np.cumsum(steps))
    if shift_last:
        p[-W:] *= np.exp(np.cumsum(rng.normal(0, shift_last, W)))
    return pd.DataFrame({"commodity_key": crop, "market_key": market, "date": dates, "modal_price": p,
                         "suspect_reason": ""})


def _preds(daily, horizon=1, err=0.0, width=0.10, n=60, crop="onion", market="indore", model="lgbm"):
    """Forecasts for the last n days whose p50 is the truth x (1+err), with a +-width interval."""
    d = daily[(daily["commodity_key"] == crop)].tail(n + horizon)
    rows = []
    prev = d["modal_price"].shift(horizon)
    for (date, actual, last) in zip(d["date"], d["modal_price"], prev):
        if np.isnan(last):
            continue
        p50 = actual * (1 + err)
        rows.append({"crop": crop, "market": market, "horizon": horizon,
                     "as_of": (date - pd.Timedelta(days=horizon)).date().isoformat(),
                     "target_date": date.date().isoformat(), "last_price": last, "model": model,
                     "degraded": False, "p10": p50 * (1 - width), "p50": p50, "p90": p50 * (1 + width),
                     "generated_at": "2026-12-20T10:00:00"})
    return pd.DataFrame(rows)


def test_join_states_and_error_columns():
    daily = _daily()
    preds = _preds(daily, n=5)
    future = preds.iloc[[0]].copy()
    future["as_of"], future["target_date"] = "2026-12-26", "2026-12-27"
    gone = preds.iloc[[1]].copy()
    gone["as_of"], gone["target_date"] = "2026-12-01", "2026-12-02"
    daily_gap = daily[daily["date"] != pd.Timestamp("2026-12-02")]
    for f in (preds, future, gone):
        f["as_of"] = pd.to_datetime(f["as_of"])
        f["target_date"] = pd.to_datetime(f["target_date"])
    ev = evaluate(pd.concat([preds, future, gone], ignore_index=True), daily_gap, TODAY)
    assert (ev["state"] == "pending").sum() == 1 and (ev["state"] == "no_report").sum() == 1
    sc = ev[ev["state"] == "scored"]
    assert len(sc) >= 4 and np.allclose(sc["abs_err"], 0) and (sc["inside"] == 1).all()
    assert sc["naive_abs_err"].gt(0).all()


def test_predictions_are_deduplicated_keeping_the_latest(tmp_path):
    daily = _daily()
    p = _preds(daily, n=3)
    p.to_parquet(tmp_path / "a.parquet")
    later = p.copy()
    later["generated_at"] = "2026-12-21T10:00:00"
    later["p50"] *= 2
    later.to_parquet(tmp_path / "b.parquet")
    got = load_predictions(tmp_path)
    assert len(got) == len(p) and np.allclose(got["p50"], later["p50"])


def test_live_metrics_wape_coverage_and_vs_naive():
    daily = _daily()
    p = _preds(daily, err=0.10, width=0.20, n=60)                  # always 10% high, interval holds
    ev = evaluate(p.assign(as_of=pd.to_datetime(p["as_of"]), target_date=pd.to_datetime(p["target_date"])), daily, TODAY)
    m = live_metrics(ev, TODAY, W).iloc[0]
    assert abs(m["wape"] - 0.10) < 1e-9 and m["coverage"] == 1.0 and abs(m["bias"] - 0.10) < 1e-9
    assert m["n"] <= W and m["vs_naive"] > 1      # a 10% miss is worse than 'last price' on a calm walk


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 0.02, 5000)
    assert psi(ref, rng.normal(0, 0.02, 500)) < 0.1
    assert psi(ref, rng.normal(0, 0.08, 500)) > 0.25


def test_drift_flags_a_volatility_regime_change():
    calm = _daily(shift_last=0.0, seed=3)
    wild = _daily(shift_last=0.12, seed=3)
    assert drift(calm, TODAY, W, 365, TH)["onion"]["level"] in ("none", "moderate")
    d = drift(wild, TODAY, W, 365, TH)["onion"]
    assert d["level"] == "major" and d["psi"] > 0.25


def _status(err, width, model="lgbm", backtest=0.05, n=60, horizon=1):
    daily = _daily(vol=0.08, iid=True)
    p = _preds(daily, err=err, width=width, n=n, model=model, horizon=horizon)
    ev = evaluate(p.assign(as_of=pd.to_datetime(p["as_of"]), target_date=pd.to_datetime(p["target_date"])), daily, TODAY)
    m = live_metrics(ev, TODAY, W)
    champs = {f"onion_h{horizon}": {"model": model, "wape": backtest, "interval_coverage": 0.8}}
    return assess(m, champs, {"onion": {"level": "none"}}, TH)


def test_status_ok_when_live_matches_the_backtest():
    r = _status(err=0.04, width=0.20)
    assert r["series"]["onion_h1"]["status"] == "ok" and r["retrain_recommended"] == []


def test_status_degrades_when_error_triples_and_recommends_retraining():
    r = _status(err=0.15, width=0.20)                               # 15% error vs a 5% backtest
    s = r["series"]["onion_h1"]
    assert s["status"] == "degraded" and "backtest" in s["reasons"][0]
    assert r["retrain_recommended"] == ["onion"]


def test_status_watch_on_moderate_error_and_low_coverage():
    assert _status(err=0.07, width=0.20)["series"]["onion_h1"]["status"] == "watch"       # 1.4x
    s = _status(err=0.04, width=0.001)["series"]["onion_h1"]                               # intervals too tight
    assert s["status"] == "degraded" and any("coverage" in r for r in s["reasons"])


def test_baseline_champion_losing_to_naive_only_warns():
    daily = _daily()
    daily = _daily(vol=0.08, iid=True)
    p = _preds(daily, err=0.0, width=0.2, n=60, model="ma7")
    p["last_price"] = p["p50"] * 1.01                               # naive is nearly perfect, ours is not
    p["p50"] = p["p50"] * 1.2
    p["p10"], p["p90"] = p["p50"] * 0.7, p["p50"] * 1.3
    ev = evaluate(p.assign(as_of=pd.to_datetime(p["as_of"]), target_date=pd.to_datetime(p["target_date"])), daily, TODAY)
    r = assess(live_metrics(ev, TODAY, W), {"onion_h1": {"model": "ma7", "wape": 0.2}}, {}, TH)
    assert r["series"]["onion_h1"]["status"] == "watch"


def test_too_few_scored_forecasts_is_insufficient_data():
    assert _status(err=0.5, width=0.2, n=10)["series"]["onion_h1"]["status"] == "insufficient_data"


def test_major_drift_with_a_watch_series_recommends_retraining():
    daily = _daily(vol=0.08, iid=True)
    p = _preds(daily, err=0.07, width=0.2)
    ev = evaluate(p.assign(as_of=pd.to_datetime(p["as_of"]), target_date=pd.to_datetime(p["target_date"])), daily, TODAY)
    r = assess(live_metrics(ev, TODAY, W), {"onion_h1": {"model": "lgbm", "wape": 0.05}},
               {"onion": {"level": "major"}}, TH)
    assert r["series"]["onion_h1"]["status"] == "watch" and r["retrain_recommended"] == ["onion"]


def test_run_monitor_writes_report_and_prometheus_metrics(tmp_path):
    daily = _daily(vol=0.08, iid=True)
    (tmp_path / "pred").mkdir()
    _preds(daily, err=0.15, width=0.2).to_parquet(tmp_path / "pred" / "x.parquet")
    daily.to_parquet(tmp_path / "daily.parquet")
    (tmp_path / "champion.json").write_text(json.dumps(
        {"champions": {"onion_h1": {"model": "lgbm", "wape": 0.05, "interval_coverage": 0.8}}}))
    rep = run_monitor(tmp_path / "pred", tmp_path / "daily.parquet", tmp_path / "champion.json",
                      tmp_path / "mon", TODAY, {"window_days": W})
    assert (tmp_path / "mon" / "evaluated.parquet").exists()
    assert json.loads((tmp_path / "mon" / "report.json").read_text())["retrain_recommended"] == ["onion"]
    text = render_metrics(rep).decode()
    assert 'mandi_live_wape{crop="onion",horizon="1"}' in text
    assert 'mandi_series_status{crop="onion",horizon="1",status="degraded"} 1.0' in text
    assert 'mandi_retrain_recommended{crop="onion"} 1.0' in text
    lines = []
    monitor.show(rep, out=lines.append)
    assert any("degraded" in l for l in lines) and any("retrain recommended for: onion" in l for l in lines)


def test_no_predictions_yet_returns_none(tmp_path):
    (tmp_path / "pred").mkdir()
    _daily().to_parquet(tmp_path / "d.parquet")
    assert run_monitor(tmp_path / "pred", tmp_path / "d.parquet", tmp_path / "c.json", tmp_path / "m", TODAY) is None
