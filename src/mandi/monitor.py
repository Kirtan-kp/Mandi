"""Join forecasts to the prices that actually arrived, and say whether the models are still good.

    python -m mandi.monitor

Inputs   data/predictions/*.parquet   every forecast the pipeline made (deduplicated per series/horizon/day)
         data/clean/daily_prices.parquet   the actual prices
         data/models/champion.json    what the models scored in the backtest (the yardstick)
Outputs  data/monitoring/evaluated.parquet   every forecast with its actual, error and interval hit
         data/monitoring/report.json         live metrics, status per crop and horizon, drift, retrain advice

Live metrics use the last `window_days` of target dates: WAPE, coverage of the P10-P90 range, bias and
`vs_naive` (our error divided by what "last price" would have scored). Status per crop and horizon:

  insufficient_data  fewer than `min_n` scored forecasts in the window
  ok / watch / degraded   live WAPE versus the backtest WAPE, interval coverage, and (for lgbm) losing to naive

Drift: population stability index (PSI) of daily log price changes, last 28 days versus the year before.
A crop is recommended for retraining when any of its forecasts is degraded, or drift is major while a
forecast is already on watch. The retrain job (next step) reads this report.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLDS = {"window_days": 28, "min_n": 30, "wape_watch": 1.25, "wape_degraded": 1.5,
              "coverage_watch": 0.70, "coverage_degraded": 0.60, "naive_margin": 1.10,
              "psi_watch": 0.10, "psi_major": 0.25, "ref_days": 365}
KEY = ["crop", "market", "horizon", "as_of"]


# ---- the join -----------------------------------------------------------------------------------
def load_predictions(pred_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(pred_dir).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["as_of"] = pd.to_datetime(df["as_of"])
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df.sort_values("generated_at").drop_duplicates(KEY, keep="last").reset_index(drop=True)


def evaluate(preds: pd.DataFrame, daily: pd.DataFrame, today: dt.date) -> pd.DataFrame:
    actual = daily.rename(columns={"commodity_key": "crop", "market_key": "market", "date": "target_date",
                                   "modal_price": "actual"})
    cols = ["crop", "market", "target_date", "actual"] + (["suspect_reason"] if "suspect_reason" in actual else [])
    df = preds.merge(actual[cols], on=["crop", "market", "target_date"], how="left")
    df["suspect_actual"] = df["suspect_reason"].fillna("") != "" if "suspect_reason" in df else False
    df = df.drop(columns=[c for c in ("suspect_reason",) if c in df])
    df["state"] = np.where(df["actual"].notna(), "scored",
                           np.where(df["target_date"].dt.date >= today, "pending", "no_report"))
    sc = df["state"] == "scored"
    df.loc[sc, "abs_err"] = (df["p50"] - df["actual"]).abs()
    df.loc[sc, "naive_abs_err"] = (df["last_price"] - df["actual"]).abs()
    df.loc[sc, "rel_err"] = (df["p50"] - df["actual"]) / df["actual"]
    has_iv = sc & df["p10"].notna() & df["p90"].notna()
    df.loc[has_iv, "inside"] = ((df["actual"] >= df["p10"]) & (df["actual"] <= df["p90"])).astype(float)
    return df


def live_metrics(ev: pd.DataFrame, today: dt.date, window_days: int) -> pd.DataFrame:
    cutoff = pd.Timestamp(today) - pd.Timedelta(days=window_days)
    w = ev[(ev["state"] == "scored") & (ev["target_date"] > cutoff)]
    rows = []
    for (crop, h), g in w.groupby(["crop", "horizon"]):
        clean = g[~g["suspect_actual"]]
        rows.append({
            "crop": crop, "horizon": int(h), "n": len(g),
            "wape": float(g["abs_err"].sum() / g["actual"].sum()),
            "wape_clean": float(clean["abs_err"].sum() / clean["actual"].sum()) if len(clean) else np.nan,
            "vs_naive": float(g["abs_err"].sum() / g["naive_abs_err"].sum()) if g["naive_abs_err"].sum() else np.nan,
            "coverage": float(g["inside"].mean()) if g["inside"].notna().any() else np.nan,
            "bias": float(g["rel_err"].mean()),
        })
    return pd.DataFrame(rows)


# ---- drift --------------------------------------------------------------------------------------
def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3 or len(cur) == 0:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift(daily: pd.DataFrame, today: dt.date, window_days: int, ref_days: int, th: dict) -> dict:
    d = daily.sort_values(["commodity_key", "market_key", "date"]).copy()
    g = d.groupby(["commodity_key", "market_key"])
    d["ret"] = np.log(d["modal_price"]).groupby([d["commodity_key"], d["market_key"]]).diff()
    d = d[g["date"].diff().dt.days.le(3).reindex(d.index).fillna(False)]
    cur_start = pd.Timestamp(today) - pd.Timedelta(days=window_days)
    out = {}
    for crop, c in d.groupby("commodity_key"):
        cur = c[c["date"] > cur_start]["ret"].dropna().to_numpy()
        ref = c[(c["date"] <= cur_start) & (c["date"] > cur_start - pd.Timedelta(days=ref_days))]["ret"].dropna().to_numpy()
        if len(cur) < 30 or len(ref) < 200:
            out[crop] = {"psi": None, "level": "insufficient_data", "price_shift": None}
            continue
        v = psi(ref, cur)
        level = "major" if v >= th["psi_major"] else "moderate" if v >= th["psi_watch"] else "none"
        lv = c[c["date"] > cur_start]["modal_price"].median() / c[(c["date"] <= cur_start) &
              (c["date"] > cur_start - pd.Timedelta(days=ref_days))]["modal_price"].median()
        out[crop] = {"psi": round(v, 4), "level": level, "price_shift": round(float(lv) - 1, 4),
                     "n_current": int(len(cur))}
    return out


# ---- status -------------------------------------------------------------------------------------
def assess(metrics: pd.DataFrame, champions: dict, drift_by_crop: dict, th: dict) -> dict:
    series = {}
    for _, m in metrics.iterrows():
        key = f"{m['crop']}_h{int(m['horizon'])}"
        champ = champions.get(key, {})
        entry = {"champion": champ.get("model"), "n": int(m["n"]), "live_wape": round(m["wape"], 4),
                 "backtest_wape": champ.get("wape"), "live_vs_naive": round(m["vs_naive"], 3),
                 "live_coverage": None if np.isnan(m["coverage"]) else round(m["coverage"], 3),
                 "bias": round(m["bias"], 4), "reasons": []}
        if m["n"] < th["min_n"]:
            entry["status"] = "insufficient_data"
            series[key] = entry
            continue
        status, why = "ok", entry["reasons"]

        def raise_to(level, reason):
            nonlocal status
            why.append(reason)
            if level == "degraded" or status == "ok":
                status = level

        bt = champ.get("wape")
        if bt:
            ratio = m["wape"] / bt
            entry["wape_vs_backtest"] = round(ratio, 3)
            if ratio > th["wape_degraded"]:
                raise_to("degraded", f"live error {m['wape']:.1%} is {ratio:.1f}x the backtest {bt:.1%}")
            elif ratio > th["wape_watch"]:
                raise_to("watch", f"live error {m['wape']:.1%} is {ratio:.1f}x the backtest {bt:.1%}")
        if not np.isnan(m["coverage"]):
            if m["coverage"] < th["coverage_degraded"]:
                raise_to("degraded", f"interval coverage {m['coverage']:.0%} (target 80%)")
            elif m["coverage"] < th["coverage_watch"]:
                raise_to("watch", f"interval coverage {m['coverage']:.0%} (target 80%)")
        if m["vs_naive"] > th["naive_margin"]:
            raise_to("degraded" if champ.get("model") == "lgbm" else "watch",
                     f"worse than just using the last price (error ratio {m['vs_naive']:.2f})")
        entry["status"] = status
        series[key] = entry
    crops = {k.rsplit("_h", 1)[0] for k in series}
    retrain = sorted(c for c in crops if
                     any(v["status"] == "degraded" for k, v in series.items() if k.startswith(c + "_h"))
                     or (drift_by_crop.get(c, {}).get("level") == "major"
                         and any(v["status"] in ("watch", "degraded") for k, v in series.items()
                                 if k.startswith(c + "_h"))))
    counts = pd.Series([v["status"] for v in series.values()]).value_counts().to_dict() if series else {}
    return {"series": series, "retrain_recommended": retrain, "summary": counts}


def run_monitor(pred_dir, daily_path, champion_path, out_dir, today: dt.date | None = None,
                thresholds: dict | None = None) -> dict | None:
    today = today or dt.date.today()
    th = {**THRESHOLDS, **(thresholds or {})}
    preds = load_predictions(pred_dir)
    if preds.empty:
        return None
    daily = pd.read_parquet(daily_path)
    ev = evaluate(preds, daily, today)
    champs = json.loads(Path(champion_path).read_text())["champions"] if Path(champion_path).exists() else {}
    metrics = live_metrics(ev, today, th["window_days"])
    dr = drift(daily, today, th["window_days"], th["ref_days"], th)
    result = assess(metrics, champs, dr, th)
    report = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "today": today.isoformat(),
              "window_days": th["window_days"], "forecasts": int(len(ev)),
              "scored": int((ev["state"] == "scored").sum()), "pending": int((ev["state"] == "pending").sum()),
              "no_report": int((ev["state"] == "no_report").sum()),
              "data_as_of": daily["date"].max().date().isoformat(), "drift": dr, **result}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out / "evaluated.parquet", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


# ---- Prometheus ---------------------------------------------------------------------------------
def render_metrics(report: dict | None) -> bytes:
    from prometheus_client import CollectorRegistry, Gauge, generate_latest
    reg = CollectorRegistry()
    if report:
        g = {n: Gauge(n, d, ["crop", "horizon"], registry=reg) for n, d in [
            ("mandi_live_wape", "WAPE of forecasts scored in the window"),
            ("mandi_backtest_wape", "WAPE of the champion in its backtest"),
            ("mandi_live_vs_naive", "live error divided by the last-price error"),
            ("mandi_live_interval_coverage", "share of actuals inside P10-P90"),
            ("mandi_live_samples", "scored forecasts in the window")]}
        st = Gauge("mandi_series_status", "1 for the current status of a crop and horizon",
                   ["crop", "horizon", "status"], registry=reg)
        for key, v in report["series"].items():
            crop, h = key.rsplit("_h", 1)
            g["mandi_live_wape"].labels(crop, h).set(v["live_wape"])
            g["mandi_live_vs_naive"].labels(crop, h).set(v["live_vs_naive"])
            g["mandi_live_samples"].labels(crop, h).set(v["n"])
            if v.get("backtest_wape") is not None:
                g["mandi_backtest_wape"].labels(crop, h).set(v["backtest_wape"])
            if v.get("live_coverage") is not None:
                g["mandi_live_interval_coverage"].labels(crop, h).set(v["live_coverage"])
            st.labels(crop, h, v["status"]).set(1)
        psi_g = Gauge("mandi_drift_psi", "PSI of daily price changes, last window vs the year before", ["crop"], registry=reg)
        rec = Gauge("mandi_retrain_recommended", "1 if monitoring recommends retraining this crop", ["crop"], registry=reg)
        for crop, d in report["drift"].items():
            if d.get("psi") is not None:
                psi_g.labels(crop).set(d["psi"])
        for crop in {k.rsplit("_h", 1)[0] for k in report["series"]}:
            rec.labels(crop).set(1 if crop in report["retrain_recommended"] else 0)
        Gauge("mandi_scored_forecasts_total", "forecasts joined to an actual price", registry=reg).set(report["scored"])
        Gauge("mandi_pending_forecasts", "forecasts whose target date has not arrived", registry=reg).set(report["pending"])
    return generate_latest(reg)


def show(report: dict, out=print) -> None:
    out(f"forecasts {report['forecasts']}: scored {report['scored']}, pending {report['pending']}, "
        f"no report that day {report['no_report']} (data as of {report['data_as_of']})")
    if report["series"]:
        out(f"\n{'series':<13}{'champion':<8}{'n':>5}{'live':>8}{'backtest':>9}{'vs_naive':>9}{'cover':>7}  status")
        for k, v in sorted(report["series"].items()):
            bt = "" if v["backtest_wape"] is None else f"{v['backtest_wape']:.1%}"
            cv = "" if v["live_coverage"] is None else f"{v['live_coverage']:.0%}"
            out(f"{k:<13}{str(v['champion']):<8}{v['n']:>5}{v['live_wape']:>8.1%}{bt:>9}{v['live_vs_naive']:>9.2f}{cv:>7}  "
                f"{v['status']}" + (f"  <- {'; '.join(v['reasons'])}" if v["reasons"] else ""))
    out("\ndrift (PSI of daily price changes): " + ", ".join(
        f"{c} {d['psi']:.2f} ({d['level']})" if d.get("psi") is not None else f"{c} n/a"
        for c, d in sorted(report["drift"].items())))
    out("retrain recommended for: " + (", ".join(report["retrain_recommended"]) or "none"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="data/predictions")
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--champions", default="data/models/champion.json")
    ap.add_argument("--out", default="data/monitoring")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=None)
    args = ap.parse_args(argv)
    report = run_monitor(args.predictions, args.daily, args.champions, args.out, args.today)
    if report is None:
        print("no forecasts yet; run python -m mandi.pipeline (or mandi.predict) first")
        return 1
    show(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
