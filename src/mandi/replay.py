"""Replay history through the whole loop: deploy, monitor, detect, retrain, promote.

    python -m mandi.replay --crop onion --t0 2023-11-01 --shock-date 2023-12-08

Two arms see exactly the same prices, day by day, using only what was known on each day:

  frozen  the models trained at t0, never touched
  loop    the same models, but a weekly monitor (live error vs backtest, interval coverage, drift)
          can trigger mandi.retrain, which promotes, demotes or keeps on a holdout

Every `--check-days` the loop arm joins its forecasts to the prices that have arrived, runs the same
monitor.assess() as production, and (at most once per `--cooldown-days`) calls retrain.run_retrain().
Models live in a temporary folder, so nothing in data/models is touched.

Output: an event timeline (first drift, first watch/degraded, each retrain decision), error before and
after the shock for both arms, and data/replay/<crop>_replay.json + .png.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_frame
from .monitor import THRESHOLDS, assess, drift, evaluate, live_metrics
from .retrain import decide, run_retrain
from .train import PARAMS, add_market_code, calibrate, fit_quantiles, predict_quantiles, save_models

HORIZONS = (1, 3, 7)


# ---- vectorised serving (same maths as predict.Forecaster) -------------------------------------
def served_bands(rows: pd.DataFrame, model: str, entry: dict, models_dir: Path, features: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=rows.index, columns=["p10", "p50", "p90"])
    iv = entry["interval"]
    if model in ("naive", "ma7"):
        center = rows["last"] if model == "naive" else rows["base_ma7"]
        lo, hi = iv.get(f"{model}_log_q10"), iv.get(f"{model}_log_q90")
        out["p50"] = center
        if lo is not None and hi is not None:
            out["p10"], out["p90"] = center * np.exp(lo), center * np.exp(hi)
        return out
    import lightgbm as lgb
    code = rows["market_key"].map(entry["markets"])
    ok = code.notna()
    if not ok.any():
        return out
    x = rows.loc[ok].copy()
    x["market_code"] = code[ok]
    x = x[features].astype(float)
    raw = np.sort(np.column_stack([lgb.Booster(model_file=str(models_dir / entry[f"q{q}"])).predict(x)
                                   for q in (10, 50, 90)]), axis=1)
    p = rows.loc[ok, "last"].to_numpy()[:, None] * np.exp(raw)
    m = iv["lgbm_margin_log"]
    out.loc[ok, "p50"] = p[:, 1]
    out.loc[ok, "p10"] = np.minimum(p[:, 0] * np.exp(-m), p[:, 1])
    out.loc[ok, "p90"] = np.maximum(p[:, 2] * np.exp(m), p[:, 1])
    return out


def predict_rows(rows: pd.DataFrame, crop: str, models_dir: Path) -> pd.DataFrame:
    """Forecast log (monitor format) for frame rows using whatever models are deployed in models_dir."""
    manifest = json.loads((models_dir / "manifest.json").read_text())
    champs = json.loads((models_dir / "champion.json").read_text())["champions"]
    parts = []
    for h, g in rows.groupby("horizon"):
        key = f"{crop}_h{int(h)}"
        if key not in champs:
            continue
        b = served_bands(g, champs[key]["model"], manifest["models"][key], models_dir, manifest["features"])
        parts.append(pd.DataFrame({
            "crop": crop, "market": g["market_key"], "horizon": int(h), "as_of": g["date"],
            "target_date": g["target_date"], "last_price": g["last"], "model": champs[key]["model"],
            "degraded": False, "p10": b["p10"], "p50": b["p50"], "p90": b["p90"],
            "generated_at": g["date"].astype(str), "target": g["target"], "base_naive": g["base_naive"]}))
    return pd.concat(parts) if parts else pd.DataFrame()


# ---- deployment at t0 ---------------------------------------------------------------------------
def deploy_initial(frame_t0: pd.DataFrame, crop: str, models_dir: Path, params: dict | None, val_days: int = 45) -> None:
    save_models(frame_t0, models_dir, params=params)
    manifest = json.loads((models_dir / "manifest.json").read_text())
    t0 = frame_t0["target_date"].max()
    champs = {}
    for h in sorted(frame_t0["horizon"].unique()):
        g = frame_t0[(frame_t0["commodity_key"] == crop) & (frame_t0["horizon"] == h)]
        val_start = t0 - pd.Timedelta(days=val_days)
        train, test = g[g["target_date"] < val_start], g[g["target_date"] >= val_start]
        wape, cov, n = 0.1, None, len(test)
        if len(train) >= 100 and len(test) >= 20:
            p = predict_quantiles(fit_quantiles(train, params), test)
            wape = float((p["pred_lgbm"] - test["target"]).abs().sum() / test["target"].sum())
            cov = float(((test["target"] >= p["pred_lgbm_p10"]) & (test["target"] <= p["pred_lgbm_p90"])).mean())
        champs[f"{crop}_h{int(h)}"] = {"model": "lgbm", "best_baseline": "ma7", "vs_best_baseline": None,
                                       "wape": round(wape, 4), "wape_best_baseline": None,
                                       "interval_coverage": None if cov is None else round(cov, 3), "n": int(n), "version": 1}
    (models_dir / "champion.json").write_text(json.dumps({"champions": champs}, indent=2))


# ---- the simulation -----------------------------------------------------------------------------
def run_replay(daily: pd.DataFrame, crop: str, t0: dt.date, end: dt.date | None = None,
               shock_date: dt.date | None = None, check_days: int = 7, cooldown_days: int = 14,
               params: dict | None = None, holdout_days: int = 28, min_train: int = 100,
               thresholds: dict | None = None, workdir: Path | None = None, min_holdout_rows: int = 100,
               log=lambda m: None) -> dict:
    th = {**THRESHOLDS, **(thresholds or {})}
    d_all = daily[daily["commodity_key"] == crop].copy()
    end = end or d_all["date"].max().date()
    work = Path(workdir or tempfile.mkdtemp(prefix="replay_"))
    models_dir, frozen_dir = work / "loop", work / "frozen"
    t0_ts = pd.Timestamp(t0)

    frame = add_market_code(build_frame(d_all[d_all["date"] <= pd.Timestamp(end)], HORIZONS))
    deploy_initial(add_market_code(build_frame(d_all[d_all["date"] <= t0_ts], HORIZONS)), crop, models_dir, params)
    shutil.copytree(models_dir, frozen_dir)

    future = frame[frame["date"] > t0_ts]
    frozen = predict_rows(future, crop, frozen_dir)

    committed, seg_start, last_retrain = [], t0_ts + pd.Timedelta(days=1), None
    timeline, events = [], []
    first = {"drift_major": None, "watch": None, "degraded": None}
    day = t0_ts + pd.Timedelta(days=check_days)
    while day <= pd.Timestamp(end):
        seg = predict_rows(frame[(frame["date"] >= seg_start) & (frame["date"] <= day)], crop, models_dir)
        log_df = pd.concat(committed + [seg], ignore_index=True)
        d_upto = d_all[d_all["date"] <= day]
        ev = evaluate(log_df.drop(columns=["target", "base_naive"]), d_upto, day.date())
        metrics = live_metrics(ev, day.date(), th["window_days"])
        dr = drift(d_upto, day.date(), th["window_days"], th["ref_days"], th)
        champs = json.loads((models_dir / "champion.json").read_text())["champions"]
        res = assess(metrics, champs, dr, th)
        statuses = [v["status"] for v in res["series"].values()]
        worst = "degraded" if "degraded" in statuses else "watch" if "watch" in statuses else (
            "ok" if "ok" in statuses else "insufficient_data")
        lvl = dr.get(crop, {}).get("level")
        row = {"date": day.date().isoformat(), "status": worst, "psi": dr.get(crop, {}).get("psi"),
               "drift": lvl, "recommended": crop in res["retrain_recommended"],
               "live_wape": None if metrics.empty else round(float(metrics["wape"].mean()), 4)}
        timeline.append(row)
        for name, hit in (("drift_major", lvl == "major"), ("watch", worst in ("watch", "degraded")),
                          ("degraded", worst == "degraded")):
            if hit and first[name] is None:
                first[name] = day.date().isoformat()
                events.append({"date": day.date().isoformat(), "event": {"drift_major": "drift turned major",
                               "watch": "a forecast went on watch", "degraded": "a forecast degraded"}[name]})
        if row["recommended"] and (last_retrain is None or (day - last_retrain).days >= cooldown_days):
            committed.append(seg)
            r = run_retrain(d_upto, models_dir, [crop], holdout_days, params=params, min_train=min_train,
                            decide_fn=functools.partial(decide, min_n=min_holdout_rows), now=day.to_pydatetime())
            acts = {d["key"]: d["action"] for d in r["decisions"]}
            events.append({"date": day.date().isoformat(), "event": "retrain evaluated",
                           "decisions": acts, "changed": r["changed"],
                           "detail": {d["key"]: {"n": d.get("n"), "reason": d["reason"]} for d in r["decisions"]}})
            log(f"{day.date()}: retrain -> {acts}")
            seg_start, last_retrain = day + pd.Timedelta(days=1), day
        day += pd.Timedelta(days=check_days)
    committed.append(predict_rows(frame[frame["date"] >= seg_start], crop, models_dir))
    loop = pd.concat(committed, ignore_index=True)
    loop = loop[loop["as_of"] > t0_ts]

    summary = compare_arms(frozen, loop, shock_date, t0)
    return {"crop": crop, "t0": t0.isoformat(), "end": end.isoformat(), "shock_date": shock_date.isoformat() if shock_date else None,
            "first": first, "events": events, "timeline": timeline, "summary": summary,
            "_frozen": frozen, "_loop": loop}


def _wape(df: pd.DataFrame, col: str = "p50") -> float | None:
    d = df.dropna(subset=[col, "target"])
    return None if d.empty or d["target"].sum() == 0 else float((d[col] - d["target"]).abs().sum() / d["target"].sum())


def compare_arms(frozen: pd.DataFrame, loop: pd.DataFrame, shock: dt.date | None, t0: dt.date) -> dict:
    """WAPE of both arms (and naive) in windows around the shock, judged by the day the forecast was made."""
    first_date = pd.Timestamp(t0)
    wins = {"all": (first_date, pd.Timestamp.max)}
    if shock:
        s = pd.Timestamp(shock)
        wins = {"before shock (to shock date)": (first_date, s), "0-30 days after": (s, s + pd.Timedelta(days=30)),
                "30-90 days after": (s + pd.Timedelta(days=30), s + pd.Timedelta(days=90)),
                "90+ days after": (s + pd.Timedelta(days=90), pd.Timestamp.max), "all": (first_date, pd.Timestamp.max)}
    out = {}
    for name, (a, b) in wins.items():
        f, l = frozen[(frozen["as_of"] > a) & (frozen["as_of"] <= b)], loop[(loop["as_of"] > a) & (loop["as_of"] <= b)]
        if f.empty:
            continue
        f = f.assign(naive=f["base_naive"])
        out[name] = {"n": int(len(f)), "frozen": _wape(f), "loop": _wape(l), "naive": _wape(f, "naive")}
    return out


def rolling_wape(df: pd.DataFrame, days: int = 28) -> pd.Series:
    d = df.dropna(subset=["p50", "target"]).assign(err=lambda x: (x["p50"] - x["target"]).abs())
    g = d.groupby("target_date").agg(err=("err", "sum"), t=("target", "sum"))
    full = g.reindex(pd.date_range(g.index.min(), g.index.max()))
    return (full["err"].rolling(days, min_periods=1).sum() / full["t"].rolling(days, min_periods=1).sum())


def plot(result: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(rolling_wape(result["_frozen"]) * 100, label="frozen models (never retrained)", color="#b3402a")
    ax.plot(rolling_wape(result["_loop"]) * 100, label="monitor + retrain loop", color="#1f6f8b")
    if result["shock_date"]:
        ax.axvline(pd.Timestamp(result["shock_date"]), color="grey", ls="--", lw=1)
        ax.text(pd.Timestamp(result["shock_date"]), ax.get_ylim()[1] * 0.97, " shock", va="top", color="grey")
    for e in result["events"]:
        if e["event"] == "retrain evaluated" and e["changed"]:
            ax.axvline(pd.Timestamp(e["date"]), color="#2a7a3b", lw=1)
    ax.set_ylabel("error, 28-day WAPE (%)")
    ax.set_title(f"{result['crop']}: frozen vs self-healing (green lines = promotions or demotions)")
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def show(result: dict, out=print) -> None:
    out(f"replay {result['crop']}: deployed {result['t0']}, replayed to {result['end']}"
        + (f", shock {result['shock_date']}" if result["shock_date"] else ""))
    out("\ntimeline")
    for e in result["events"]:
        extra = ""
        if e["event"] == "retrain evaluated":
            extra = "  " + ", ".join(f"{k.split('_h')[1]}d:{v}" for k, v in e["decisions"].items())
        out(f"  {e['date']}  {e['event']}{extra}")
        if e["event"] == "retrain evaluated" and not e["changed"]:
            why = {v["reason"] for v in e.get("detail", {}).values()}
            if why:
                out("      no change: " + "; ".join(sorted(why))[:150])
    if result["shock_date"]:
        for name in ("drift_major", "watch", "degraded"):
            f = result["first"][name]
            if f:
                lag = (dt.date.fromisoformat(f) - dt.date.fromisoformat(result["shock_date"])).days
                out(f"  first {name.replace('_', ' ')}: {f} ({lag:+d} days from the shock date)")
    out(f"\n{'window':<30}{'n':>7}{'frozen':>9}{'loop':>8}{'naive':>8}")
    for name, s in result["summary"].items():
        fmt = lambda v: "   n/a" if v is None else f"{v:>8.1%}"
        out(f"{name:<30}{s['n']:>7}{fmt(s['frozen'])}{fmt(s['loop'])}{fmt(s['naive'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--crop", default="onion")
    ap.add_argument("--t0", type=dt.date.fromisoformat, default=dt.date(2023, 11, 1), help="day the first models are deployed")
    ap.add_argument("--end", type=dt.date.fromisoformat, default=None)
    ap.add_argument("--shock-date", type=dt.date.fromisoformat, default=dt.date(2023, 12, 8),
                    help="when the shock began (default: the onion export ban announced 8 Dec 2023; verify before quoting)")
    ap.add_argument("--check-days", type=int, default=7)
    ap.add_argument("--cooldown-days", type=int, default=14)
    ap.add_argument("--min-holdout-rows", type=int, default=100, help="smallest holdout a promote/demote may rest on")
    ap.add_argument("--holdout-days", type=int, default=90, help="window of recent origins the retrain gate scores")
    ap.add_argument("--out", default="data/replay")
    args = ap.parse_args(argv)
    daily = pd.read_parquet(args.daily)
    if args.t0 < daily["date"].min().date() + dt.timedelta(days=200):
        print(f"data starts {daily['date'].min().date()}; choose --t0 at least ~200 days later so there is history to train on")
        return 1
    print("replaying (retrains take a few seconds each) ...", flush=True)
    r = run_replay(daily, args.crop, args.t0, args.end, args.shock_date, args.check_days, args.cooldown_days,
                   min_holdout_rows=args.min_holdout_rows, holdout_days=args.holdout_days, log=lambda m: print("  " + m, flush=True))
    show(r)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in r.items() if not k.startswith("_")}
    (out / f"{args.crop}_replay.json").write_text(json.dumps(clean, indent=2, default=str))
    png = out / f"{args.crop}_replay.png"
    print(f"\nwrote {out / (args.crop + '_replay.json')}" + (f" and {png}" if plot(r, png) else " (install matplotlib for the chart)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
