import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from mandi.api import create_app
from mandi.features import build_frame
from mandi.predict import ForecastError, Forecaster
from mandi.train import save_models

FEST = np.array([pd.Timestamp("2026-11-08")], dtype="datetime64[ns]")
FAST = dict(n_estimators=30, num_leaves=7, min_child_samples=10)
TODAY = dt.date(2026, 12, 22)


def _daily(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for crop in ("wheat", "tomato"):
        for m in ("indore", "ujjain", "dewas"):
            dates = pd.date_range("2025-01-01", "2026-12-20")
            dates = dates[rng.random(len(dates)) > 0.2]
            level = 2000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
            rows.append(pd.DataFrame({"commodity_key": crop, "market_key": m, "date": dates,
                                      "modal_price": level * np.exp(rng.normal(0, 0.04, len(dates))),
                                      "suspect_reason": ""}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture()
def env(tmp_path):
    daily = _daily()
    models = tmp_path / "models"
    frame = build_frame(daily, horizons=(1, 3, 7), festivals=FEST)
    save_models(frame, models, params=FAST)
    champs = {}
    for crop, picks in {"wheat": ("lgbm", "ma7", "naive"), "tomato": ("naive", "naive", "naive")}.items():
        for h, pick in zip((1, 3, 7), picks):
            champs[f"{crop}_h{h}"] = {"model": pick, "best_baseline": "ma7", "vs_best_baseline": 0.95,
                                       "wape": 0.04, "wape_best_baseline": 0.045, "interval_coverage": 0.8, "n": 900}
    (models / "champion.json").write_text(json.dumps({"champions": champs}))
    daily_path = tmp_path / "daily.parquet"
    daily.to_parquet(daily_path)
    aliases = tmp_path / "aliases.yaml"
    aliases.write_text("commodity:\n  wheat: wheat\n  tomato: tomato\nmarket:\n  {}\n")
    fest = tmp_path / "festivals.yaml"
    fest.write_text("festivals:\n  diwali: [2026-11-08]\n")
    fc = Forecaster(models, daily_path, aliases, fest, today=TODAY)
    return fc, models, daily_path, TestClient(create_app(fc))


def test_each_champion_type_serves_an_ordered_forecast(env):
    fc, *_ = env
    seen = set()
    for h in (1, 3, 7):
        f = fc.forecast("wheat", "indore", h)
        p = f["forecast"]
        assert p["p10"] <= p["p50"] <= p["p90"] and f["last_price"] > 0
        assert f["as_of"] == "2026-12-20" or f["as_of"] < "2026-12-21"
        assert f["target_date"] == (dt.date.fromisoformat(f["as_of"]) + dt.timedelta(days=h)).isoformat()
        seen.add(f["model"])
    assert seen == {"lgbm", "ma7", "naive"}


def test_baseline_champions_use_the_documented_center(env):
    fc, *_ = env
    row = fc.live[(fc.live["commodity_key"] == "wheat") & (fc.live["market_key"] == "indore")
                  & (fc.live["horizon"] == 3)].iloc[0]
    f = fc.forecast("wheat", "indore", 3)                      # ma7 champion
    assert abs(f["forecast"]["p50"] - round(row["base_ma7"], 1)) < 0.06
    f = fc.forecast("wheat", "indore", 7)                      # naive champion
    assert f["forecast"]["p50"] == round(row["last"], 1)


def test_unknown_inputs_get_helpful_errors(env):
    fc, *_ = env
    with pytest.raises(ForecastError) as e:
        fc.forecast("mango", "indore", 1)
    assert e.value.status == 404 and "wheat" in e.value.message
    with pytest.raises(ForecastError) as e:
        fc.forecast("wheat", "bhopal", 1)
    assert e.value.status == 404 and "indore" in e.value.message
    with pytest.raises(ForecastError) as e:
        fc.forecast("wheat", "indore", 5)
    assert e.value.status == 400


def test_market_names_are_normalised(env):
    fc, *_ = env
    assert fc.forecast("Wheat", "Indore APMC", 1)["market"] == "indore"


def test_missing_model_file_falls_back_to_the_best_baseline(env):
    fc, models, *_ = env
    (models / "wheat_h1_q50.txt").unlink()
    f = fc.forecast("wheat", "indore", 1)
    assert f["degraded"] and f["model"] == "ma7" and any("unavailable" in w for w in f["warnings"])


def test_stale_data_is_flagged(env):
    fc, models, daily_path, _ = env
    fc.today = dt.date(2027, 1, 10)
    f = fc.forecast("tomato", "ujjain", 1)
    assert f["data_age_days"] >= 20 and any("days old" in w for w in f["warnings"])
    assert fc.health()["status"] == "stale_data"


def test_http_endpoints(env):
    *_, client = env
    r = client.get("/forecast", params={"crop": "wheat", "market": "indore", "horizon": 1})
    assert r.status_code == 200 and r.json()["model"] == "lgbm"
    assert client.get("/forecast", params={"crop": "mango", "market": "x"}).status_code == 404
    assert client.get("/forecast", params={"crop": "wheat", "market": "indore", "horizon": 5}).status_code == 400
    assert client.get("/forecast", params={"crop": "wheat", "market": "indore", "horizon": 0}).status_code == 422
    assert client.get("/markets", params={"crop": "wheat"}).json()["markets"] == ["dewas", "indore", "ujjain"]
    h = client.get("/health").json()
    assert h["champions"] == {"lgbm": 1, "ma7": 1, "naive": 4} and h["series"] == 6
    assert client.get("/champions").json()["champions"]["wheat_h1"]["model"] == "lgbm"


def test_reload_picks_up_new_data(env):
    fc, models, daily_path, client = env
    d = pd.read_parquet(daily_path)
    new = d[d["date"] == d["date"].max()].copy()
    new["date"] += pd.Timedelta(days=1)
    pd.concat([d, new]).to_parquet(daily_path)
    before = client.get("/health").json()["data_as_of"]
    after = client.post("/admin/reload").json()["data_as_of"]
    assert after > before


def test_batch_forecast_covers_every_series_and_horizon(env):
    fc, *_ = env
    df = fc.forecast_all()
    assert len(df) == 2 * 3 * 3 and not df["degraded"].any()
    assert (df["p10"] <= df["p50"]).all() and (df["p50"] <= df["p90"]).all()


def test_metrics_endpoint_counts_requests_without_minting_labels_from_user_input(env, tmp_path, monkeypatch):
    fc, models, daily_path, client = env
    client.get("/forecast", params={"crop": "wheat", "market": "indore", "horizon": 1})
    client.get("/forecast", params={"crop": "junk-1", "market": "x", "horizon": 1})
    client.get("/forecast", params={"crop": "junk-2", "market": "x", "horizon": 1})
    text = client.get("/metrics").text
    assert 'mandi_forecast_requests_total{crop="wheat",horizon="1",model="lgbm",outcome="ok"} 1.0' in text
    assert 'crop="invalid",horizon="invalid",model="none",outcome="error_404"} 2.0' in text
    assert "junk" not in text


def test_metrics_expose_the_serving_champions_and_data_age(env):
    fc, models, daily_path, client = env
    text = client.get("/metrics").text
    assert 'mandi_champion{crop="wheat",horizon="1",model="' in text
    assert text.count("mandi_champion{") == len(fc.champions)
    assert "mandi_data_age_days " in text and "mandi_series_served " in text


def test_grafana_dashboard_only_queries_metrics_the_api_exports(env):
    import json
    import re
    from pathlib import Path
    fc, models, daily_path, client = env
    client.get("/forecast", params={"crop": "wheat", "market": "indore", "horizon": 1})   # counters print only once used
    dash = json.loads((Path(__file__).parent.parent / "monitoring/grafana/dashboards/mandi.json").read_text())
    exprs = [t["expr"] for p in dash["panels"] for t in p["targets"]]
    exprs += [v["query"]["query"] for v in dash["templating"]["list"]]
    wanted = {m for e in exprs for m in re.findall(r"\bmandi_[a-z_0-9]+", e)}
    assert len(wanted) >= 8
    # live-accuracy and drift metrics only exist once monitoring has produced a report
    from mandi.monitor import render_metrics
    report = {"forecasts": 1, "scored": 1, "pending": 0, "no_report": 0, "data_as_of": "2026-01-01",
              "series": {"onion_h1": {"champion": "naive", "n": 100, "live_wape": .1, "backtest_wape": .1,
                                      "live_vs_naive": 1.0, "live_coverage": .8, "status": "ok", "reasons": []}},
              "drift": {"onion": {"psi": 0.1, "level": "moderate"}}, "retrain_recommended": []}
    exported = set(re.findall(r"^(mandi_[a-z_0-9]+)", client.get("/metrics").text + render_metrics(report).decode(), re.M))
    assert wanted <= exported, wanted - exported
