import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mandi import pipeline
from mandi.backfill import land
from mandi.pipeline import check_clean_gate, check_day_counts, load_config, run_daily
from mandi.schema import to_canonical
from mandi.sources.base import SourceError

D0 = dt.date(2026, 12, 10)


class FakeSource:
    name = "fake"

    def __init__(self):
        self.rows_per_market = 10
        self.mode = {}                       # day -> "garbage" | "partial" | "empty" | "error"

    def fetch_day(self, day, state):
        mode = self.mode.get(day)
        if mode == "error":
            raise SourceError("simulated outage")
        if mode == "empty":
            return
        rng = np.random.default_rng(day.toordinal())
        n = 2 if mode == "partial" else self.rows_per_market
        rows = []
        for market in ("Indore", "Ujjain"):
            for _ in range(n):
                modal = 2400 + rng.normal(0, 20)
                rows.append({"state": "Madhya Pradesh", "district": market, "market": market,
                             "commodity": "Wheat", "variety": "x", "grade": "FAQ",
                             "min_price": -5 if mode == "garbage" else modal - 200,
                             "max_price": modal + 200, "modal_price": modal,
                             "arrival_date": day.isoformat()})
        yield to_canonical(pd.DataFrame(rows), "fake")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    (tmp_path / "scope.yaml").write_text("state: Madhya Pradesh\n")
    (tmp_path / "aliases.yaml").write_text("commodity:\n  wheat: wheat\nmarket:\n  {}\n")
    (tmp_path / "sel.yaml").write_text("series:\n  wheat:\n  - {market: indore}\n  - {market: ujjain}\n")
    cfg = load_config(tmp_path / "missing.yaml")
    cfg["paths"] = {"raw": str(tmp_path / "raw"), "data": str(tmp_path / "data"), "models": "m",
                    "selection": str(tmp_path / "sel.yaml"), "scope": str(tmp_path / "scope.yaml"),
                    "aliases": str(tmp_path / "aliases.yaml")}
    src = FakeSource()
    land(src, D0 - dt.timedelta(days=60), D0 - dt.timedelta(days=1), "Madhya Pradesh", cfg["paths"]["raw"],
         refresh_days=1, progress=lambda m: None, today=D0)
    calls = {"predict": 0, "reload": 0, "alerts": []}

    def predict():
        calls["predict"] += 1
        return 7

    def reload():
        calls["reload"] += 1

    return cfg, src, calls, predict, reload, tmp_path


def _live(cfg, name="daily_prices.parquet"):
    return Path(cfg["paths"]["data"]) / "clean" / name


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(env, today, **kw):
    cfg, src, calls, predict, reload, _ = env
    return run_daily(cfg, src, today, kw.get("predict_fn", predict), kw.get("reload_fn", reload),
                     lambda text: calls["alerts"].append(text))


def test_happy_path_promotes_forecasts_and_reloads(env):
    cfg, _, calls, *_ = env
    r = _run(env, D0)
    assert r["status"] == "ok", [s for s in r["steps"] if s["status"] != "ok"]
    assert [s["step"] for s in r["steps"]] == ["ingest", "day_counts", "clean", "quality_gate",
                                              "promote", "forecast", "reload_api"]
    assert _live(cfg).exists() and calls["predict"] == 1 and calls["reload"] == 1 and not calls["alerts"]
    latest = json.loads((Path(cfg["paths"]["data"]) / "reports" / "pipeline" / "latest.json").read_text())
    assert latest["status"] == "ok"
    assert not (Path(cfg["paths"]["data"]) / "staging").exists()


def test_second_run_keeps_the_previous_version_for_rollback(env):
    cfg, *_ = env
    _run(env, D0)
    first = len(pd.read_parquet(_live(cfg)))
    _run(env, D0 + dt.timedelta(days=1))
    assert len(pd.read_parquet(_live(cfg))) > first
    assert len(pd.read_parquet(_live(cfg, "daily_prices.prev.parquet"))) == first


def test_fault_injection_garbage_day_is_blocked_and_live_data_untouched(env):
    cfg, src, calls, *_ = env
    _run(env, D0)
    before = _digest(_live(cfg))
    calls["predict"] = calls["reload"] = 0
    bad_day = D0 + dt.timedelta(days=1)
    src.mode[bad_day] = "garbage"
    src.rows_per_market = 60
    r = _run(env, bad_day)
    gate = [s for s in r["steps"] if s["step"] == "quality_gate"][0]
    assert r["status"] == "failed" and gate["status"] == "failed" and "quarantine rate" in gate["detail"]
    assert _digest(_live(cfg)) == before                         # yesterday's data still serves
    assert calls["predict"] == 0 and calls["reload"] == 0         # nothing downstream ran
    assert calls["alerts"] and "FAILED at quality_gate" in calls["alerts"][0]
    assert "unchanged" in calls["alerts"][0]


def test_pipeline_recovers_when_the_source_is_fixed(env):
    cfg, src, calls, *_ = env
    _run(env, D0)
    day = D0 + dt.timedelta(days=1)
    src.mode[day], src.rows_per_market = "garbage", 60
    assert _run(env, day)["status"] == "failed"
    src.mode.clear()
    src.rows_per_market = 10
    assert _run(env, day)["status"] == "ok"                      # same day, source now sane


def test_full_source_outage_fails_ingest_alerts_and_keeps_serving_old_data(env):
    cfg, src, calls, *_ = env
    _run(env, D0)
    before = _digest(_live(cfg))
    calls["predict"] = calls["reload"] = 0
    day = D0 + dt.timedelta(days=1)
    for i in range(cfg["refresh_days"]):
        src.mode[day - dt.timedelta(days=i)] = "error"
    r = _run(env, day)
    assert r["status"] == "failed" and r["steps"][-1]["step"] == "ingest"
    assert "after 2 attempts" in r["steps"][-1]["detail"]
    assert _digest(_live(cfg)) == before and calls["predict"] == 0
    assert calls["alerts"] and "FAILED at ingest" in calls["alerts"][0]


def test_one_failed_day_warns_and_is_retried_next_run(env):
    cfg, src, calls, *_ = env
    day = D0 + dt.timedelta(days=1)
    src.mode[day] = "error"
    r = _run(env, day)
    ing = r["steps"][0]
    assert ing["step"] == "ingest" and ing["status"] == "warn" and "will retry" in ing["detail"]
    assert r["status"] == "warn" and calls["predict"] == 1       # older days still clean and serve
    src.mode.clear()
    assert _run(env, day)["status"] == "ok"                      # next run picks the day up


def test_partial_and_empty_days_only_warn(env):
    cfg, src, calls, *_ = env
    day = D0
    src.mode[day - dt.timedelta(days=1)] = "partial"
    src.mode[day] = "empty"                                       # today not published yet
    r = _run(env, day)
    counts = [s for s in r["steps"] if s["step"] == "day_counts"][0]
    assert r["status"] == "warn" and counts["status"] == "warn"
    assert "provisional" in counts["detail"] and str(day) + ": no rows" not in counts["detail"]
    assert calls["predict"] == 1                                  # still promoted and served


def test_reload_failure_is_a_warning_not_a_failure(env):
    def boom():
        raise ConnectionError("api down")
    r = _run(env, D0, reload_fn=boom)
    assert r["status"] == "warn" and r["steps"][-1]["step"] == "reload_api"


def test_forecast_failure_fails_the_run(env):
    def boom():
        raise FileNotFoundError("no trained models")
    r = _run(env, D0, predict_fn=boom)
    assert r["status"] == "failed" and r["steps"][-1]["step"] == "forecast"


def test_day_count_check_ignores_today_but_flags_missing_past_days():
    today = dt.date(2026, 12, 10)
    counts = {today - dt.timedelta(days=2): 0, today - dt.timedelta(days=1): 400, today: 0}
    w = check_day_counts(counts, [2000] * 28, today, 0.5)
    assert len(w) == 2 and "12-08: no rows" in w[0] and "12-09: only 400" in w[1]


@pytest.mark.parametrize("change,expect", [
    ({}, []),
    ({"quarantine_rate": 0.05}, ["above the 3% limit", "jumped"]),
    ({"quarantine_rate": 0.025}, ["jumped"]),                      # under the 3% limit but over 2x the usual 1%
    ({"daily_rows": 900}, ["shrank"]),
    ({"series": 48}, ["series count fell"]),
    ({"suspect_share": 0.06}, ["suspect-day share"]),
])
def test_clean_gate(change, expect):
    gates = pipeline.DEFAULT_GATES
    prev = {"quarantine_rate": 0.0109, "daily_rows": 1000, "series": 49, "suspect_share": 0.008}
    new = {**prev, **change}
    got = check_clean_gate(new, prev, gates)
    assert len(got) == len(expect) and all(any(e in g for g in got) for e in expect)
    assert check_clean_gate(prev, None, gates) == []              # first run has nothing to compare to


def test_default_config_loads_without_a_file(tmp_path):
    cfg = load_config(tmp_path / "nope.yaml")
    assert cfg["refresh_days"] == 5 and cfg["gates"]["max_quarantine_rate"] == 0.03


def test_monitor_step_warns_and_alerts_when_retraining_is_recommended(env):
    cfg, src, calls, predict, reload, _ = env
    rep = {"scored": 120, "series": {"onion_h3": {"status": "degraded"}, "wheat_h1": {"status": "ok"}},
           "retrain_recommended": ["onion"]}
    r = run_daily(cfg, src, D0, predict, reload, lambda t: calls["alerts"].append(t), lambda: rep)
    mon = r["steps"][-1]
    assert mon["step"] == "monitor" and mon["status"] == "warn" and "onion_h3" in mon["detail"]
    assert r["status"] == "warn" and any("retraining recommended for onion" in a for a in calls["alerts"])


def test_monitor_step_is_ok_with_no_history_and_never_fails_the_run(env):
    cfg, src, calls, predict, reload, _ = env
    r = run_daily(cfg, src, D0, predict, reload, None, lambda: None)
    assert r["steps"][-1]["status"] == "ok" and "no earlier forecasts" in r["steps"][-1]["detail"]

    def boom():
        raise ValueError("bad parquet")
    r = run_daily(cfg, src, D0, predict, reload, None, boom)
    assert r["steps"][-1]["status"] == "warn" and r["status"] == "warn"


REC = {"scored": 120, "series": {"onion_h3": {"status": "degraded"}}, "retrain_recommended": ["onion"]}


def test_retrain_step_runs_when_recommended_and_refreshes_forecasts_and_api(env):
    cfg, src, calls, predict, reload, _ = env
    seen = []

    def retrain(crops):
        seen.append(crops)
        return {"changed": ["onion_h3"], "decisions": [{"key": "onion_h3", "action": "promote"},
                                                       {"key": "onion_h1", "action": "keep"}]}
    r = run_daily(cfg, src, D0, predict, reload, lambda t: calls["alerts"].append(t), lambda: REC, retrain)
    step = [s for s in r["steps"] if s["step"] == "retrain"][0]
    assert seen == [["onion"]] and step["status"] == "ok" and "onion_h3 (promote)" in step["detail"]
    assert calls["predict"] == 2 and calls["reload"] == 2                   # once normally, once after the retrain
    assert any(a.startswith("mandi retrain: onion_h3 -> promote") for a in calls["alerts"])


def test_retrain_that_keeps_everything_does_not_refresh_or_alert(env):
    cfg, src, calls, predict, reload, _ = env
    r = run_daily(cfg, src, D0, predict, reload, lambda t: calls["alerts"].append(t), lambda: REC,
                  lambda crops: {"changed": [], "decisions": [{"key": "onion_h3", "action": "keep"}]})
    step = [s for s in r["steps"] if s["step"] == "retrain"][0]
    assert "kept the current models" in step["detail"] and calls["predict"] == 1
    assert not any(a.startswith("mandi retrain") for a in calls["alerts"])


def test_retrain_is_skipped_when_disabled_or_not_recommended_and_its_failure_only_warns(env):
    cfg, src, calls, predict, reload, _ = env
    cfg["auto_retrain"] = False
    r = run_daily(cfg, src, D0, predict, reload, None, lambda: REC, lambda c: 1 / 0)
    assert not any(s["step"] == "retrain" for s in r["steps"])
    cfg["auto_retrain"] = True
    ok = {"scored": 120, "series": {}, "retrain_recommended": []}
    r = run_daily(cfg, src, D0, predict, reload, None, lambda: ok, lambda c: 1 / 0)
    assert not any(s["step"] == "retrain" for s in r["steps"])

    def boom(crops):
        raise RuntimeError("no models")
    r = run_daily(cfg, src, D0, predict, reload, None, lambda: REC, boom)
    step = [s for s in r["steps"] if s["step"] == "retrain"][0]
    assert step["status"] == "warn" and "models unchanged" in step["detail"] and r["status"] == "warn"


def test_api_url_env_override(monkeypatch, tmp_path):
    monkeypatch.delenv("MANDI_API_URL", raising=False)
    assert load_config(tmp_path / "none.yaml")["api_url"] == "http://127.0.0.1:8000"
    monkeypatch.setenv("MANDI_API_URL", "http://api:8000")
    assert load_config(tmp_path / "none.yaml")["api_url"] == "http://api:8000"


def test_promote_permission_error_fails_the_run_instead_of_crashing(env, monkeypatch):
    import mandi.pipeline as pl

    def denied(staging, live):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(pl, "promote", denied)
    r = _run(env, D0)
    assert r["status"] == "failed" and r["steps"][-1]["step"] == "promote"
    assert env[2]["alerts"] and env[2]["predict"] == 0


def test_promote_does_not_copy_file_metadata(env, monkeypatch):
    import shutil
    def no_copy2(*a, **k):
        raise AssertionError("copy2 touches utime, which bind mounts refuse")
    monkeypatch.setattr(shutil, "copy2", no_copy2)
    assert _run(env, D0)["status"] in ("ok", "warn")
