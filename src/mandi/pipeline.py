"""Daily refresh: ingest -> gate -> clean (staged) -> gate -> promote -> forecast -> reload API.

    python -m mandi.pipeline            # run once (schedule it daily; see README)
    python -m mandi.pipeline --today 2026-12-26

New data is cleaned into data/staging first. Quality gates compare it with the data currently being
served; if a gate fails the live files are left untouched (yesterday's data keeps serving), the run
is reported as failed and, if ALERT_CHAT_ID is set, an alert goes to Telegram. Passing data replaces
the live files and the previous version is kept as *.prev.parquet for rollback.

After forecasting, the monitor joins earlier forecasts to actual prices; when it recommends retraining a
crop (and auto_retrain is true) mandi.retrain evaluates a challenger on a holdout and promotes, demotes
or keeps, then forecasts and the API are refreshed.

Gates (config/pipeline.yaml): quarantine rate and its jump versus the previous run, shrinkage of the
clean table, share of suspect days, loss of series. Partial or empty days from the source only warn
and are re-fetched on the next run (refresh_days).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

from .backfill import land
from .clean import run_clean
from .landing import count_rows
from .sources import load_sources
from .sources.base import SourceError

FILES = [("clean", "daily_prices.parquet"), ("quarantine", "quarantine.parquet"),
         ("reports", "validation_report.json")]
DEFAULT_GATES = {"partial_day_ratio": 0.5, "trailing_days": 28, "max_quarantine_rate": 0.03,
                 "max_quarantine_jump": 2.0, "max_daily_rows_drop": 0.02, "max_suspect_share": 0.03,
                 "min_series": 1.0}


def load_config(path: str | Path = "config/pipeline.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) if Path(path).exists() else {}
    cfg.setdefault("source", "datagov_variety")
    cfg.setdefault("refresh_days", 5)
    cfg.setdefault("api_url", "http://127.0.0.1:8000")
    if os.getenv("MANDI_API_URL"):  # containers reach the API by service name, not localhost
        cfg["api_url"] = os.environ["MANDI_API_URL"]
    cfg.setdefault("auto_retrain", True)
    cfg["paths"] = {"raw": "data/raw", "data": "data", "models": "data/models",
                    "selection": "config/selected_series.yaml", "scope": "config/scope.yaml",
                    "aliases": "config/aliases.yaml", **cfg.get("paths", {})}
    cfg["gates"] = {**DEFAULT_GATES, **cfg.get("gates", {})}
    return cfg


# ---- gates (pure, tested) -----------------------------------------------------------------------
def check_day_counts(counts: dict[dt.date, int], history: list[int], today: dt.date,
                     partial_ratio: float) -> list[str]:
    """Warnings about empty, partial or missing recent days. Never blocks the run."""
    warns = []
    median = float(pd.Series([h for h in history if h > 0]).median()) if any(h > 0 for h in history) else 0.0
    for day, n in sorted(counts.items()):
        if n == 0:
            if day < today:
                warns.append(f"{day}: no rows from the source (not published yet, or an outage)")
        elif median and n < partial_ratio * median:
            warns.append(f"{day}: only {n} rows vs a typical {median:.0f}; provisional, re-fetched next run")
    return warns


def check_clean_gate(new: dict, prev: dict | None, gates: dict) -> list[str]:
    """Reasons the new clean data must NOT replace the live data (empty list = pass)."""
    bad = []
    q = new["quarantine_rate"]
    if q > gates["max_quarantine_rate"]:
        bad.append(f"quarantine rate {q:.2%} is above the {gates['max_quarantine_rate']:.0%} limit")
    if prev:
        pq = prev["quarantine_rate"]
        if q > gates["max_quarantine_jump"] * max(pq, 0.005):
            bad.append(f"quarantine rate jumped from {pq:.2%} to {q:.2%}")
        if new["daily_rows"] < prev["daily_rows"] * (1 - gates["max_daily_rows_drop"]):
            bad.append(f"clean table shrank from {prev['daily_rows']:,} to {new['daily_rows']:,} rows")
        if new["series"] < prev["series"] * gates["min_series"]:
            bad.append(f"series count fell from {prev['series']} to {new['series']}")
    if new["suspect_share"] > gates["max_suspect_share"]:
        bad.append(f"suspect-day share {new['suspect_share']:.1%} is above {gates['max_suspect_share']:.0%}")
    return bad


# ---- promotion ----------------------------------------------------------------------------------
def promote(staging: Path, live: Path) -> None:
    """Replace live files with the staged ones, keeping the old parquet as <name>.prev.parquet."""
    for sub, name in FILES:
        src, dst = staging / sub / name, live / sub / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.copyfile(dst, dst.with_name(dst.stem + ".prev" + dst.suffix))  # no metadata: bind mounts refuse utime
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)


# ---- steps --------------------------------------------------------------------------------------
class Run:
    def __init__(self):
        self.steps: list[dict] = []
        self.t0 = time.time()

    def step(self, name: str, status: str, detail: str = "", **data) -> dict:
        s = {"step": name, "status": status, "detail": detail, **data}
        self.steps.append(s)
        icon = {"ok": "OK  ", "warn": "WARN", "failed": "FAIL", "skipped": "skip"}[status]
        print(f"[{icon}] {name:<14}{detail}", flush=True)
        return s

    @property
    def status(self) -> str:
        sts = {s["status"] for s in self.steps}
        return "failed" if "failed" in sts else "warn" if "warn" in sts else "ok"


def run_daily(cfg: dict, source, today: dt.date | None = None, predict_fn=None, reload_fn=None,
              notify_fn=None, monitor_fn=None, retrain_fn=None) -> dict:
    """Run every step; returns the run report (also written to data/reports/pipeline/)."""
    today = today or dt.date.today()
    P, G = cfg["paths"], cfg["gates"]
    live, staging = Path(P["data"]), Path(P["data"]) / "staging"
    run = Run()
    state = yaml.safe_load(open(P["scope"]))["state"]

    def finish() -> dict:
        report = {"date": today.isoformat(), "status": run.status, "seconds": round(time.time() - run.t0, 1),
                  "steps": run.steps}
        out = live / "reports" / "pipeline"
        out.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, default=str)
        (out / f"{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(text)
        (out / "latest.json").write_text(text)
        if run.status == "failed" and notify_fn:
            bad = next(s for s in run.steps if s["status"] == "failed")
            try:
                notify_fn(f"mandi pipeline FAILED at {bad['step']}: {bad['detail']}. "
                          "Live data and forecasts were left unchanged.")
            except Exception as e:                           # an alert must never break the run
                print(f"could not send alert: {type(e).__name__}", flush=True)
        print(f"\nrun {report['status']} in {report['seconds']}s", flush=True)
        return report

    # 1 ingest
    n_days = cfg["refresh_days"]
    start = today - dt.timedelta(days=n_days - 1)
    rows = failed_days = None
    for attempt in (1, 2):
        try:
            rows, files, failed_days = land(source, start, today, state, P["raw"], refresh_days=n_days,
                                            progress=lambda m: None, today=today)
            break
        except SourceError as e:
            if attempt == 2:
                run.step("ingest", "failed", f"source error after 2 attempts: {e}")
                return finish()
            time.sleep(5)
    if failed_days:
        run.step("ingest", "warn", f"{rows} rows landed; {len(failed_days)} days failed "
                 f"({', '.join(d.isoformat() for d in failed_days)}), will retry next run", rows=rows)
    else:
        run.step("ingest", "ok", f"{rows} rows landed for {start} .. {today}", rows=rows)

    # 2 day-count check
    days = [start + dt.timedelta(days=i) for i in range(n_days)]
    counts = {d: count_rows(P["raw"], source.name, d) for d in days}
    hist_days = [start - dt.timedelta(days=i) for i in range(1, G["trailing_days"] + 1)]
    history = [count_rows(P["raw"], source.name, d) for d in hist_days]
    warns = check_day_counts(counts, history, today, G["partial_day_ratio"])
    run.step("day_counts", "warn" if warns else "ok", "; ".join(warns) if warns else
             "recent days look complete", counts={d.isoformat(): n for d, n in counts.items()})

    # 3 clean into staging
    prev_path = live / "reports" / "validation_report.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else None
    if staging.exists():
        shutil.rmtree(staging)
    try:
        new = run_clean(P["raw"], P["selection"], P["scope"], P["aliases"], staging)
    except Exception as e:
        run.step("clean", "failed", f"{type(e).__name__}: {e}")
        return finish()
    if new is None:
        run.step("clean", "failed", "no raw data to clean")
        return finish()
    run.step("clean", "ok", f"{new['daily_rows']:,} daily rows, {new['series']} series, "
             f"{new['quarantine_rate']:.2%} quarantined", report=new)

    # 4 gate
    bad = check_clean_gate(new, prev, G)
    if bad:
        run.step("quality_gate", "failed", "; ".join(bad))
        return finish()
    run.step("quality_gate", "ok", "new data passed every check")

    # 5 promote
    try:
        promote(staging, live)
    except OSError as e:
        run.step("promote", "failed", f"could not replace live data ({type(e).__name__}: {e}); live data unchanged or partly updated, check data/clean and *.prev.parquet")
        return finish()
    shutil.rmtree(staging, ignore_errors=True)
    run.step("promote", "ok", "live data replaced (previous kept as *.prev.parquet)")

    # 6 forecast
    if predict_fn is not None:
        try:
            n = predict_fn()
            run.step("forecast", "ok", f"{n} forecasts written")
        except Exception as e:
            run.step("forecast", "failed", f"{type(e).__name__}: {e}")
            return finish()

    # 7 reload the API
    if reload_fn is not None:
        try:
            reload_fn()
            run.step("reload_api", "ok", "API now serving the new data")
        except Exception as e:
            run.step("reload_api", "warn", f"API not reloaded ({type(e).__name__}); restart it or POST /admin/reload")

    # 8 monitor: join earlier forecasts to the prices that arrived
    if monitor_fn is not None:
        try:
            rep = monitor_fn()
        except Exception as e:
            run.step("monitor", "warn", f"monitoring failed ({type(e).__name__}: {e})")
            return finish()
        if rep is None:
            run.step("monitor", "ok", "no earlier forecasts to evaluate yet")
        else:
            bad = sorted(k for k, v in rep["series"].items() if v["status"] == "degraded")
            watch = sorted(k for k, v in rep["series"].items() if v["status"] == "watch")
            detail = (f"{rep['scored']} forecasts scored; degraded: {', '.join(bad) or 'none'}; "
                      f"watch: {', '.join(watch) or 'none'}; retrain recommended: "
                      f"{', '.join(rep['retrain_recommended']) or 'none'}")
            run.step("monitor", "warn" if bad or rep["retrain_recommended"] else "ok", detail)
            if rep["retrain_recommended"] and notify_fn:
                try:
                    notify_fn("mandi monitor: retraining recommended for " + ", ".join(rep["retrain_recommended"])
                              + ". Degraded: " + (", ".join(bad) or "none"))
                except Exception:
                    pass
            # 9 retrain: challenger vs served on a holdout; promote, demote or keep
            if rep["retrain_recommended"] and retrain_fn is not None and cfg.get("auto_retrain", True):
                try:
                    res = retrain_fn(rep["retrain_recommended"])
                except Exception as e:
                    run.step("retrain", "warn", f"retraining failed ({type(e).__name__}: {e}); models unchanged")
                    return finish()
                acts = {d["key"]: d["action"] for d in res["decisions"]}
                changed = res["changed"]
                run.step("retrain", "ok", ("changed: " + ", ".join(f"{k} ({acts[k]})" for k in changed))
                         if changed else "evaluated challengers; kept the current models",
                         decisions=res["decisions"])
                if changed:
                    for fn, label in ((predict_fn, "forecast"), (reload_fn, "reload_api")):
                        if fn is None:
                            continue
                        try:
                            fn()
                        except Exception as e:
                            run.step(label + "_2", "warn", f"after retrain: {type(e).__name__}")
                    if notify_fn:
                        try:
                            notify_fn("mandi retrain: " + ", ".join(f"{k} -> {acts[k]}" for k in changed))
                        except Exception:
                            pass
    return finish()


# ---- default wiring -----------------------------------------------------------------------------
def make_predict_fn(cfg: dict, today: dt.date):
    def fn() -> int:
        from .predict import Forecaster
        P = cfg["paths"]
        fc = Forecaster(P["models"], Path(P["data"]) / "clean" / "daily_prices.parquet", today=today)
        df = fc.forecast_all()
        out = Path(P["data"]) / "predictions"
        out.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / f"{today.isoformat()}.parquet", index=False)
        return len(df)
    return fn


def make_reload_fn(cfg: dict):
    def fn() -> None:
        requests.post(cfg["api_url"].rstrip("/") + "/admin/reload", timeout=10).raise_for_status()
    return fn


def make_monitor_fn(cfg: dict, today: dt.date):
    def fn():
        from .monitor import run_monitor
        P = cfg["paths"]
        data = Path(P["data"])
        return run_monitor(data / "predictions", data / "clean" / "daily_prices.parquet",
                           Path(P["models"]) / "champion.json", data / "monitoring", today)
    return fn


def make_retrain_fn(cfg: dict):
    def fn(crops):
        from .retrain import run_retrain
        P = cfg["paths"]
        daily = pd.read_parquet(Path(P["data"]) / "clean" / "daily_prices.parquet")
        return run_retrain(daily, P["models"], crops)
    return fn


def make_notify_fn():
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("ALERT_CHAT_ID", "").strip()
    if not (token and chat):
        return None
    from .bot import Telegram
    tg = Telegram(token)
    return lambda text: tg.call("sendMessage", chat_id=chat, text=text)


def run_from_config(config: str = "config/pipeline.yaml", sources_path: str = "config/sources.yaml",
                    today: dt.date | None = None, forecast: bool = True) -> dict:
    """Wire the real source, forecaster, API reload and alerts, then run once."""
    cfg = load_config(config)
    today = today or dt.date.today()
    source = load_sources(sources_path)[cfg["source"]]
    return run_daily(cfg, source, today, make_predict_fn(cfg, today) if forecast else None,
                     make_reload_fn(cfg), make_notify_fn(), make_monitor_fn(cfg, today) if forecast else None,
                     make_retrain_fn(cfg) if forecast else None)


def main(argv=None) -> int:
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True) or None, override=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/pipeline.yaml")
    ap.add_argument("--sources", default="config/sources.yaml")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=None)
    ap.add_argument("--no-forecast", action="store_true")
    args = ap.parse_args(argv)
    report = run_from_config(args.config, args.sources, args.today, not args.no_forecast)
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
