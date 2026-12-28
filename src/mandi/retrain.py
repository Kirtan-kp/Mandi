"""Retrain a crop's models when monitoring says they have gone stale, and promote only on evidence.

    python -m mandi.retrain                    # crops that mandi.monitor recommends
    python -m mandi.retrain --crops onion --dry-run
    python -m mandi.retrain --rollback         # undo the last retrain (restores the archived models)

For each horizon of a crop, on the most recent `holdout_days` of origins (which the challenger never
saw in training; a deployed lgbm model is only scored on targets after its own training cutoff):

    challenger  new LightGBM models trained only on rows whose target day is before the holdout
    served      what is deployed today (lgbm models, moving average or naive)
    baselines   naive and 7-day moving average

    promote  challenger MAE < 0.98 x the best of (served, naive, ma7) and its interval coverage >= 60%
    demote   served model is >5% worse than the best baseline -> serve that baseline instead
    keep     otherwise (also when the holdout has too few rows)

Promoted models are refit on ALL data before being saved. Before anything changes, manifest.json,
champion.json and the affected model files are copied to data/models/archive/<timestamp>/, so
`--rollback` can restore them. Every decision is appended to data/models/retrain_log.jsonl.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_frame
from .train import MIN_TRAIN, add_market_code, calibrate, fit_and_save, fit_quantiles, predict_quantiles

MARGIN, DEMOTE_RATIO, MIN_N, MIN_COVERAGE = 0.98, 1.05, 100, 0.60


def decide(mae: dict, n: int, coverage: float, margin: float = MARGIN, demote_ratio: float = DEMOTE_RATIO,
           min_n: int = MIN_N, min_coverage: float = MIN_COVERAGE) -> tuple[str, str]:
    """(action, reason). mae has keys served, challenger, naive, ma7 measured on the same holdout rows."""
    if n < min_n:
        return "keep", f"only {n} holdout rows (need {min_n}); no change"
    best_name, best = min((("naive", mae["naive"]), ("ma7", mae["ma7"])), key=lambda kv: kv[1])
    if mae["challenger"] < margin * min(mae["served"], best):
        if coverage < min_coverage:
            return "keep", f"challenger is more accurate but its interval coverage {coverage:.0%} is too low"
        return "promote", (f"challenger MAE {mae['challenger']:.0f} beats served {mae['served']:.0f} "
                           f"and best baseline {best_name} {best:.0f}")
    if mae["served"] > demote_ratio * best:
        return f"demote:{best_name}", (f"served MAE {mae['served']:.0f} is worse than {best_name} {best:.0f} "
                                       "and the challenger does not beat it; falling back")
    return "keep", f"served MAE {mae['served']:.0f} is competitive (challenger {mae['challenger']:.0f}, best baseline {best:.0f})"


def served_p50(rows: pd.DataFrame, model: str, entry: dict, models_dir: Path, features: list[str]) -> pd.Series:
    """The deployed model's P50 for historic rows (NaN where it cannot predict, e.g. unseen market)."""
    if model == "naive":
        return rows["last"]
    if model == "ma7":
        return rows["base_ma7"]
    import lightgbm as lgb
    code = rows["market_key"].map(entry["markets"])
    ok = code.notna()
    out = pd.Series(np.nan, index=rows.index)
    path = models_dir / entry["q50"]
    if ok.any() and path.exists():
        x = rows.loc[ok].copy()
        x["market_code"] = code[ok]
        pred = lgb.Booster(model_file=str(path)).predict(x[features].astype(float))
        out.loc[ok] = rows.loc[ok, "last"].to_numpy() * np.exp(pred)
    return out


def compare_horizon(g: pd.DataFrame, holdout_start: pd.Timestamp, served_model: str, entry: dict,
                    models_dir: Path, features: list[str], params: dict | None, min_train: int, cal_days: int,
                    served_through: pd.Timestamp | None = None):
    """Holdout metrics for one crop and horizon, or None when there is not enough data.

    A deployed lgbm model has seen every target up to `served_through`; scoring it on those would flatter
    it against a challenger that has not, so only later targets count. (Baselines have no training.)"""
    train = g[g["target_date"] < holdout_start]
    test = g[g["date"] >= holdout_start]
    if served_model == "lgbm" and served_through is not None:
        test = test[test["target_date"] > served_through]
    if len(train) < min_train or test.empty:
        return None
    cal = calibrate(g, holdout_start, cal_days, params, min_train)
    p = predict_quantiles(fit_quantiles(train, params), test)
    lo = np.minimum(p["pred_lgbm_p10"] * np.exp(-cal["margin"]), p["pred_lgbm"])
    hi = np.maximum(p["pred_lgbm_p90"] * np.exp(cal["margin"]), p["pred_lgbm"])
    served = served_p50(test, served_model, entry, models_dir, features)
    ok = served.notna()
    t = test.loc[ok, "target"]
    mae = {"served": float((served[ok] - t).abs().mean()), "challenger": float((p.loc[ok, "pred_lgbm"] - t).abs().mean()),
           "naive": float((test.loc[ok, "base_naive"] - t).abs().mean()),
           "ma7": float((test.loc[ok, "base_ma7"] - t).abs().mean())}
    cov = float(((t >= lo[ok]) & (t <= hi[ok])).mean()) if ok.any() else float("nan")
    return {"n": int(ok.sum()), "mae": mae, "coverage": cov,
            "wape_challenger": mae["challenger"] / float(t.mean()),
            "wape_best_baseline": min(mae["naive"], mae["ma7"]) / float(t.mean())}


def run_retrain(daily: pd.DataFrame, models_dir: str | Path, crops: list[str], holdout_days: int = 28,
                dry_run: bool = False, params: dict | None = None, min_train: int = MIN_TRAIN,
                cal_days: int = 120, decide_fn=decide, now: dt.datetime | None = None) -> dict:
    models_dir = Path(models_dir)
    now = now or dt.datetime.now()
    manifest = json.loads((models_dir / "manifest.json").read_text())
    champ_doc = json.loads((models_dir / "champion.json").read_text())
    champs = champ_doc["champions"]
    horizons = sorted({int(k.rsplit("_h", 1)[1]) for k in manifest["models"]})
    frame = add_market_code(build_frame(daily, tuple(horizons)))
    holdout_start = frame["date"].max() - pd.Timedelta(days=holdout_days - 1)
    end = frame["target_date"].max() + pd.Timedelta(days=1)

    decisions, plan = [], []
    for crop in crops:
        for h in horizons:
            key = f"{crop}_h{h}"
            g = frame[(frame["commodity_key"] == crop) & (frame["horizon"] == h)]
            if key not in champs or g.empty:
                continue
            served = champs[key]["model"]
            entry = manifest["models"][key]
            through = pd.Timestamp(entry.get("trained_through") or manifest["trained_on_targets_through"])
            m = compare_horizon(g, holdout_start, served, entry, models_dir,
                                manifest["features"], params, min_train, cal_days, through)
            if m is None:
                d = {"key": key, "action": "keep", "reason": "not enough data to evaluate a challenger"}
            else:
                action, reason = decide_fn(m["mae"], m["n"], m["coverage"])
                d = {"key": key, "action": action, "reason": reason, "served": served, "n": m["n"],
                     "mae": {k: round(v, 1) for k, v in m["mae"].items()}, "coverage": round(m["coverage"], 3)}
                d["_m"], d["_g"] = m, g
            decisions.append(d)
            if d["action"] != "keep":
                plan.append(d)

    archive = None
    if plan and not dry_run:
        archive = models_dir / "archive" / now.strftime("%Y%m%d-%H%M%S")
        archive.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(models_dir / "manifest.json", archive / "manifest.json")
        shutil.copyfile(models_dir / "champion.json", archive / "champion.json")
        for d in plan:
            for q in ("q10", "q50", "q90"):
                f = models_dir / manifest["models"][d["key"]][q]
                if f.exists():
                    shutil.copyfile(f, archive / f.name)
        for e in manifest["models"].values():          # pin each model's own cutoff before the global date moves
            e.setdefault("trained_through", manifest["trained_on_targets_through"])
        for d in plan:
            key, g, m = d["key"], d["_g"], d["_m"]
            crop, h = key.rsplit("_h", 1)
            prev = champs[key]
            best_name = "naive" if m["mae"]["naive"] <= m["mae"]["ma7"] else "ma7"
            if d["action"] == "promote":
                new_entry = fit_and_save(g, crop, int(h), models_dir, end, params, min_train, cal_days)
                manifest["models"][key] = new_entry
                champs[key] = {"model": "lgbm", "best_baseline": best_name,
                               "vs_best_baseline": round(m["mae"]["challenger"] / min(m["mae"]["naive"], m["mae"]["ma7"]), 4),
                               "wape": round(m["wape_challenger"], 4), "wape_best_baseline": round(m["wape_best_baseline"], 4),
                               "interval_coverage": round(m["coverage"], 3), "n": m["n"],
                               "version": prev.get("version", 1) + 1, "promoted_at": now.isoformat(timespec="seconds"),
                               "previous_model": prev["model"], "basis": f"{len(g[g['date'] >= holdout_start])} holdout rows"}
            else:                                           # demote to the better baseline
                cal = calibrate(g, end, cal_days, params, min_train)
                iv = manifest["models"][key]["interval"]
                iv.update({"ma7_log_q10": round(cal["ma7_lo"], 6), "ma7_log_q90": round(cal["ma7_hi"], 6),
                           "naive_log_q10": round(cal["naive_lo"], 6), "naive_log_q90": round(cal["naive_hi"], 6),
                           "n_cal": cal["n_cal"]})
                base_wape = m["wape_best_baseline"]
                champs[key] = {"model": best_name, "best_baseline": best_name, "vs_best_baseline": None,
                               "wape": round(base_wape, 4), "wape_best_baseline": round(base_wape, 4),
                               "interval_coverage": None, "n": m["n"], "version": prev.get("version", 1) + 1,
                               "promoted_at": now.isoformat(timespec="seconds"), "previous_model": prev["model"],
                               "basis": "demoted: previous model lost to this baseline on the holdout"}
        manifest["trained_on_targets_through"] = max(manifest["trained_on_targets_through"],
                                                     frame["target_date"].max().date().isoformat())
        (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        champ_doc["champions"] = champs
        champ_doc["generated"] = now.date().isoformat()
        (models_dir / "champion.json").write_text(json.dumps(champ_doc, indent=2))

    clean = [{k: v for k, v in d.items() if not k.startswith("_")} for d in decisions]
    result = {"time": now.isoformat(timespec="seconds"), "dry_run": dry_run, "holdout_start": holdout_start.date().isoformat(),
              "archive": str(archive) if archive else None, "decisions": clean,
              "changed": [d["key"] for d in plan] if not dry_run else []}
    if not dry_run:
        with open(models_dir / "retrain_log.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
    return result


def rollback(models_dir: str | Path) -> str | None:
    """Restore the newest archive (manifest, champions, model files). Returns its name, or None."""
    models_dir = Path(models_dir)
    root = models_dir / "archive"
    candidates = sorted(p for p in root.glob("*") if p.is_dir() and not p.name.endswith(".restored")) if root.exists() else []
    if not candidates:
        return None
    arc = candidates[-1]
    for f in arc.iterdir():
        shutil.copyfile(f, models_dir / f.name)
    arc.rename(arc.with_name(arc.name + ".restored"))
    with open(models_dir / "retrain_log.jsonl", "a") as fh:
        fh.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "rollback_of": arc.name}) + "\n")
    return arc.name


def show(result: dict, out=print) -> None:
    out(f"holdout: origins from {result['holdout_start']}" + ("   (dry run, nothing changed)" if result["dry_run"] else ""))
    out(f"{'series':<12}{'action':<14}{'n':>5}  {'served':>7}{'chall.':>8}{'naive':>7}{'ma7':>7}  reason")
    for d in result["decisions"]:
        m = d.get("mae")
        cols = f"{d['n']:>5}  {m['served']:>7.0f}{m['challenger']:>8.0f}{m['naive']:>7.0f}{m['ma7']:>7.0f}" if m else " " * 36
        out(f"{d['key']:<12}{d['action']:<14}{cols}  {d['reason']}")
    out(("changed: " + ", ".join(result["changed"]) + f"; archived to {result['archive']}") if result["changed"]
        else "no models changed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default="data/models")
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--monitor", default="data/monitoring/report.json")
    ap.add_argument("--crops", nargs="+")
    ap.add_argument("--holdout-days", type=int, default=28)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    args = ap.parse_args(argv)

    if args.rollback:
        name = rollback(args.models_dir)
        print(f"restored models from archive {name}" if name else "no archive to restore")
        _reload(args.api)
        return 0 if name else 1
    crops = args.crops
    if not crops:
        mon = Path(args.monitor)
        crops = json.loads(mon.read_text()).get("retrain_recommended", []) if mon.exists() else []
        if not crops:
            print("monitoring does not recommend retraining any crop (use --crops to force an evaluation)")
            return 0
    result = run_retrain(pd.read_parquet(args.daily), args.models_dir, crops, args.holdout_days, args.dry_run)
    show(result)
    if result["changed"]:
        _reload(args.api)
    return 0


def _reload(api: str) -> None:
    import requests
    try:
        requests.post(api.rstrip("/") + "/admin/reload", timeout=10).raise_for_status()
        print("API reloaded")
    except Exception as e:
        print(f"API not reloaded ({type(e).__name__}); restart it or POST /admin/reload")


if __name__ == "__main__":
    raise SystemExit(main())
