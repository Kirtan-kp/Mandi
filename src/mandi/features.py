"""Leak-free features for forecasting a market's modal price h days ahead.

    frame = build_frame(daily, horizons=(1, 3, 7))

One row per (series, origin day, horizon). An origin is a day the market reported a price. Every
feature uses data from the origin day or earlier; only `target` looks forward. Rows whose target
day has no report are dropped (no actual to score against).

Also carries the baseline predictions (`base_naive`, `base_ma7`, `base_seasonal`) and suspect
flags so a backtest can score every model on the same rows, with and without flagged days.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LAGS = (1, 2, 3, 7, 14, 28)
FEATURES = (
    ["log_last"] + [f"ret_{k}" for k in LAGS]
    + ["ma7_ratio", "ma14_ratio", "ma28_ratio", "std14", "n_reports_14", "days_since_report",
       "dow_origin", "dow_target", "month_target", "days_to_festival", "days_since_festival", "horizon"]
)
BASELINES = ("base_naive", "base_ma7", "base_seasonal")
FESTIVAL_CAP = 60


def load_festivals(path: str | Path = "config/festivals.yaml") -> np.ndarray:
    doc = yaml.safe_load(Path(path).read_text())
    dates = [pd.Timestamp(d) for ds in doc["festivals"].values() for d in ds]
    return np.array(sorted(dates), dtype="datetime64[ns]")


def festival_gaps(dates: pd.Series, festivals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(days until next festival, days since last festival), each capped at FESTIVAL_CAP."""
    d = dates.to_numpy().astype("datetime64[ns]")
    nxt_i = np.searchsorted(festivals, d, side="left")
    prv_i = np.searchsorted(festivals, d, side="right") - 1
    day = np.timedelta64(1, "D")
    to_next = np.where(nxt_i < len(festivals), (festivals[np.minimum(nxt_i, len(festivals) - 1)] - d) / day, FESTIVAL_CAP)
    since = np.where(prv_i >= 0, (d - festivals[np.maximum(prv_i, 0)]) / day, FESTIVAL_CAP)
    return np.minimum(to_next, FESTIVAL_CAP), np.minimum(since, FESTIVAL_CAP)


def _series_frame(g: pd.DataFrame, horizons, min_history: int, festivals: np.ndarray,
                  live: bool = False) -> pd.DataFrame:
    g = g.sort_values("date")
    cal = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
    price = g.set_index("date")["modal_price"].reindex(cal)
    flag = (g.set_index("date")["suspect_reason"] != "").reindex(cal).fillna(False).astype(bool) \
        if "suspect_reason" in g else pd.Series(False, index=cal)
    asof = price.ffill()
    logp = np.log(price)
    reported = price.notna()
    prev_report = pd.Series(cal.where(reported), index=cal).ffill().shift(1)

    f = pd.DataFrame(index=cal)
    f["last"] = price
    f["log_last"] = logp
    for k in LAGS:
        f[f"ret_{k}"] = np.log(price) - np.log(asof.shift(k))
    for w in (7, 14, 28):
        f[f"ma{w}_ratio"] = price.rolling(w, min_periods=1).mean() / price
    f["std14"] = logp.rolling(14, min_periods=3).std()
    f["n_reports_14"] = price.rolling(14, min_periods=1).count()
    f["days_since_report"] = (pd.Series(cal, index=cal) - prev_report).dt.days
    f["dow_origin"] = cal.dayofweek
    f["suspect_origin"] = flag
    f["_ma7"] = price.rolling(7, min_periods=1).mean()
    origin_ok = reported & (np.arange(len(cal)) >= min_history)
    if live:                                   # serving: only the latest report, target unknown
        origin_ok &= pd.Series(cal == g["date"].max(), index=cal)

    parts = []
    for h in horizons:
        x = f[origin_ok].copy()
        tgt = price.shift(-h)[origin_ok]
        keep = pd.Series(True, index=tgt.index) if live else tgt.notna()
        x, tgt = x[keep], tgt[keep]
        x["horizon"] = h
        x["target"] = tgt
        x["suspect_target"] = flag.shift(-h, fill_value=False)[origin_ok][keep]
        x["target_date"] = x.index + pd.Timedelta(days=h)
        x["dow_target"] = x["target_date"].dt.dayofweek
        x["month_target"] = x["target_date"].dt.month
        x["days_to_festival"], x["days_since_festival"] = festival_gaps(x["target_date"], festivals)
        x["base_naive"] = x["last"]
        x["base_ma7"] = x["_ma7"]
        x["base_seasonal"] = asof.shift(364 - h)[origin_ok][keep]
        parts.append(x)
    out = pd.concat(parts) if parts else f.iloc[0:0]
    out.index.name = "date"
    return out.drop(columns="_ma7").reset_index()


def build_frame(daily: pd.DataFrame, horizons=(1, 3, 7), min_history: int = 28,
                festivals: np.ndarray | None = None, live: bool = False) -> pd.DataFrame:
    """live=True: one row per series and horizon for its LATEST report (target NaN), for serving."""
    festivals = load_festivals() if festivals is None else festivals
    parts = []
    for (crop, market), g in daily.groupby(["commodity_key", "market_key"], sort=True):
        p = _series_frame(g, horizons, min_history, festivals, live)
        p.insert(0, "market_key", market)
        p.insert(0, "commodity_key", crop)
        parts.append(p)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
