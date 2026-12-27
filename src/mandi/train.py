"""LightGBM quantile models, walk-forward backtest and MLflow tracking.

    python -m mandi.train                      # backtest last 365 days, retrain every 90 days
    python -m mandi.train --no-mlflow --no-save

Per crop and horizon, three models (P10, P50, P90) predict log(target / last price). Features come
from mandi.features. Walk-forward: for each test fold the models are trained only on rows whose
TARGET day is before the fold starts, so nothing the model learns was unknown at forecast time.

Adds to the frame: pred_lgbm (P50), pred_lgbm_p10/p90 (calibrated), pred_lgbm_raw_p10/p90 (as the
model produced them) and pred_ma7_p10/p90 (moving-average forecast with an empirical interval).

Calibration (conformalized quantile regression): before each fold, a model trained on older rows is
scored on the most recent `cal_days` whose targets are already known; the miss distance outside
[P10, P90] gives a margin that widens (or narrows) the fold's interval so it reaches 80% coverage.

Champion gate: per crop and horizon the LightGBM model is only chosen if it beats the BEST baseline
(naive or 7-day moving average, whichever has the lower MAE) by more than 2% in the backtest;
otherwise that best baseline is the champion. The
decision and its evidence go to data/models/champion.json.

Finally trains on everything and saves data/models/<crop>_h<h>_q<q>.txt + manifest.json (with each
series' interval margins), which the serving layer will load.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import models_in, score, show
from .features import FEATURES, build_frame

QUANTILES = (0.1, 0.5, 0.9)
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              random_state=0, verbose=-1)
MIN_TRAIN = 200
COLS = FEATURES + ["market_code"]


def add_market_code(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["market_code"] = f.groupby("commodity_key")["market_key"].transform(
        lambda s: pd.Categorical(s, categories=sorted(s.unique())).codes)
    return f


def _xy(df: pd.DataFrame):
    return df[COLS], np.log(df["target"] / df["last"])


def fit_quantiles(train: pd.DataFrame, params: dict | None = None) -> dict:
    import lightgbm as lgb
    X, y = _xy(train)
    return {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **{**PARAMS, **(params or {})})
                  .fit(X, y, categorical_feature=["market_code"]) for q in QUANTILES}


def predict_quantiles(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    raw = np.column_stack([models[q].predict(df[COLS]) for q in QUANTILES])
    raw.sort(axis=1)                                   # no crossing quantiles
    return pd.DataFrame(df["last"].to_numpy()[:, None] * np.exp(raw),
                        index=df.index, columns=["pred_lgbm_p10", "pred_lgbm", "pred_lgbm_p90"])


def conformal_margin(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, coverage: float = 0.8) -> float:
    """CQR margin: how far to widen [lo, hi] (negative = narrow) to reach `coverage` on these points."""
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    k = min(int(np.ceil((n + 1) * coverage)), n)
    return float(np.sort(scores)[k - 1])


def calibrate(g: pd.DataFrame, start: pd.Timestamp, cal_days: int = 120, params: dict | None = None,
              min_train: int = MIN_TRAIN, min_cal: int = 50) -> dict:
    """Interval calibration for forecasts made from `start`, using only targets known before it."""
    cal_start = start - pd.Timedelta(days=cal_days)
    cal = g[(g["target_date"] >= cal_start) & (g["target_date"] < start)]
    out = {"margin": 0.0, "ma7_lo": np.nan, "ma7_hi": np.nan, "naive_lo": np.nan, "naive_hi": np.nan,
           "n_cal": int(len(cal))}
    if len(cal) < min_cal:
        return out
    r = np.log(cal["target"] / cal["base_ma7"])
    out["ma7_lo"], out["ma7_hi"] = float(r.quantile(0.1)), float(r.quantile(0.9))
    rn = np.log(cal["target"] / cal["last"])
    out["naive_lo"], out["naive_hi"] = float(rn.quantile(0.1)), float(rn.quantile(0.9))
    cal_train = g[g["target_date"] < cal_start]
    if len(cal_train) >= min_train:
        m = fit_quantiles(cal_train, params)
        raw = np.column_stack([m[q].predict(cal[COLS]) for q in QUANTILES])
        raw.sort(axis=1)
        out["margin"] = conformal_margin(raw[:, 0], raw[:, 2], np.log(cal["target"] / cal["last"]).to_numpy())
    return out


def walk_forward(frame: pd.DataFrame, test_start: pd.Timestamp, fold_days: int = 90,
                 params: dict | None = None, min_train: int = MIN_TRAIN,
                 cal_days: int = 120, min_cal: int = 50) -> pd.DataFrame:
    """Predictions for every origin on/after test_start, from models trained only on the past."""
    frame = add_market_code(frame)
    last_origin = frame["date"].max()
    out = []
    for (crop, h), g in frame.groupby(["commodity_key", "horizon"]):
        start = test_start
        while start <= last_origin:
            end = start + pd.Timedelta(days=fold_days)
            train = g[g["target_date"] < start]
            test = g[(g["date"] >= start) & (g["date"] < end)]
            if len(train) >= min_train and not test.empty:
                cal = calibrate(g, start, cal_days, params, min_train, min_cal)
                p = predict_quantiles(fit_quantiles(train, params), test)
                p["pred_lgbm_raw_p10"], p["pred_lgbm_raw_p90"] = p["pred_lgbm_p10"], p["pred_lgbm_p90"]
                p["pred_lgbm_p10"] = np.minimum(p["pred_lgbm_raw_p10"] * np.exp(-cal["margin"]), p["pred_lgbm"])
                p["pred_lgbm_p90"] = np.maximum(p["pred_lgbm_raw_p90"] * np.exp(cal["margin"]), p["pred_lgbm"])
                p["pred_ma7_p10"] = test["base_ma7"] * np.exp(cal["ma7_lo"])
                p["pred_ma7_p90"] = test["base_ma7"] * np.exp(cal["ma7_hi"])
                p["pred_naive_p10"] = test["last"] * np.exp(cal["naive_lo"])
                p["pred_naive_p90"] = test["last"] * np.exp(cal["naive_hi"])
                out.append(p)
            start = end
    cols = ["pred_lgbm_p10", "pred_lgbm", "pred_lgbm_p90", "pred_lgbm_raw_p10", "pred_lgbm_raw_p90",
            "pred_ma7_p10", "pred_ma7_p90", "pred_naive_p10", "pred_naive_p90"]
    preds = pd.concat(out) if out else pd.DataFrame(columns=cols)
    return frame.join(preds)


def interval_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Coverage of each P10-P90 interval: lgbm_raw (as trained), lgbm (calibrated), ma7, naive."""
    rows = []
    for name in ("lgbm_raw", "lgbm", "ma7", "naive"):
        lo, hi = f"pred_{name}_p10", f"pred_{name}_p90"
        if lo not in frame:
            continue
        d = frame.dropna(subset=[lo, hi])
        for (crop, h), g in d.groupby(["commodity_key", "horizon"]):
            rows.append({"crop": crop, "horizon": int(h), "model": name, "n": len(g),
                         "coverage": float(((g["target"] >= g[lo]) & (g["target"] <= g[hi])).mean()),
                         "rel_width": float(((g[hi] - g[lo]) / g["last"]).median())})
    return pd.DataFrame(rows)


def choose_champions(table: pd.DataFrame, intervals: pd.DataFrame, margin: float = 0.98,
                     min_n: int = 300) -> dict:
    """LightGBM must beat the best baseline's MAE by > (1 - margin) on enough rows, else that baseline serves."""
    champs = {}
    for (crop, h), g in table.groupby(["crop", "horizon"]):
        base = g[g["model"].isin(["naive", "ma7"])].sort_values("mae")
        lg = g[g["model"] == "lgbm"]
        if base.empty:
            continue
        best = base.iloc[0]
        ratio = float(lg["mae"].iat[0] / best["mae"]) if not lg.empty and best["mae"] else None
        wins = (ratio is not None and int(lg["n"].iat[0]) >= min_n and ratio < margin)
        row = lg.iloc[0] if wins else best
        pick = "lgbm" if wins else str(best["model"])
        iv = intervals[(intervals["crop"] == crop) & (intervals["horizon"] == h) & (intervals["model"] == pick)]
        champs[f"{crop}_h{int(h)}"] = {
            "model": pick,
            "best_baseline": str(best["model"]),
            "vs_best_baseline": None if ratio is None else round(ratio, 4),
            "wape": round(float(row["wape"]), 4),
            "wape_best_baseline": round(float(best["wape"]), 4),
            "interval_coverage": round(float(iv["coverage"].iat[0]), 3) if not iv.empty else None,
            "n": int(row["n"]),
        }
    return champs


def fit_and_save(g: pd.DataFrame, crop: str, h: int, out_dir: Path, end: pd.Timestamp,
                 params: dict | None = None, min_train: int = MIN_TRAIN, cal_days: int = 120,
                 min_cal: int = 50) -> dict:
    """Fit P10/P50/P90 on every row of g, save the three model files, return the manifest entry."""
    cal = calibrate(g, end, cal_days, params, min_train, min_cal)
    markets = {m: int(c) for m, c in g.groupby("market_key")["market_code"].first().items()}
    entry = {"markets": markets, "trained_through": g["target_date"].max().date().isoformat(), "interval": {
        "lgbm_margin_log": round(cal["margin"], 6),
        "ma7_log_q10": None if np.isnan(cal["ma7_lo"]) else round(cal["ma7_lo"], 6),
        "ma7_log_q90": None if np.isnan(cal["ma7_hi"]) else round(cal["ma7_hi"], 6),
        "naive_log_q10": None if np.isnan(cal["naive_lo"]) else round(cal["naive_lo"], 6),
        "naive_log_q90": None if np.isnan(cal["naive_hi"]) else round(cal["naive_hi"], 6),
        "n_cal": cal["n_cal"]}}
    for q, model in fit_quantiles(g, params).items():
        name = f"{crop}_h{int(h)}_q{int(q * 100)}.txt"
        model.booster_.save_model(str(out_dir / name))
        entry[f"q{int(q * 100)}"] = name
    return entry


def save_models(frame: pd.DataFrame, out_dir: Path, params: dict | None = None,
                min_train: int = MIN_TRAIN, cal_days: int = 120, min_cal: int = 50) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = add_market_code(frame)
    end = frame["target_date"].max() + pd.Timedelta(days=1)
    manifest = {"features": COLS, "quantiles": list(QUANTILES), "models": {},
                "trained_on_targets_through": frame["target_date"].max().date().isoformat()}
    for (crop, h), g in frame.groupby(["commodity_key", "horizon"]):
        if len(g) >= min_train:
            manifest["models"][f"{crop}_h{int(h)}"] = fit_and_save(g, crop, int(h), out_dir, end, params,
                                                                   min_train, cal_days, min_cal)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _log_mlflow(args, table, intervals, champions, report_path: Path, models_dir: Path | None) -> None:
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{Path(args.mlflow_db).resolve().as_posix()}")
    mlflow.set_experiment("mandi-price-forecast")
    with mlflow.start_run(run_name="lgbm-quantile-walkforward"):
        mlflow.log_params({**PARAMS, "test_days": args.test_days, "fold_days": args.fold_days,
                           "horizons": ",".join(map(str, args.horizons)), "quantiles": ",".join(map(str, QUANTILES))})
        for _, r in table[table["model"] == "lgbm"].iterrows():
            tag = f"{r['crop']}_h{int(r['horizon'])}"
            mlflow.log_metrics({f"{tag}_wape": r["wape"], f"{tag}_vs_ma7": r["vs_ma7"],
                                f"{tag}_vs_naive": r["vs_naive"]})
        for _, r in intervals[intervals["model"] == "lgbm"].iterrows():
            mlflow.log_metric(f"{r['crop']}_h{int(r['horizon'])}_coverage", r["coverage"])
        mlflow.log_metric("lgbm_champions", sum(c["model"] == "lgbm" for c in champions.values()))
        for name in ("ma7", "naive"):
            mlflow.log_metric(f"{name}_champions", sum(c["model"] == name for c in champions.values()))
        mlflow.log_artifact(str(report_path))
        if models_dir is not None and models_dir.exists():
            mlflow.log_artifacts(str(models_dir), artifact_path="models")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 7])
    ap.add_argument("--test-days", type=int, default=365)
    ap.add_argument("--fold-days", type=int, default=90)
    ap.add_argument("--cal-days", type=int, default=120, help="recent days used to calibrate intervals")
    ap.add_argument("--models-dir", default="data/models")
    ap.add_argument("--report", default="data/reports/model_report.json")
    ap.add_argument("--mlflow-db", default="mlflow.db", help="local SQLite file MLflow tracks runs in")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    daily = pd.read_parquet(args.daily)
    frame = build_frame(daily, tuple(args.horizons))
    test_start = daily["date"].max() - pd.Timedelta(days=args.test_days) + pd.Timedelta(days=1)
    print(f"walk-forward from {test_start.date()}, retraining every {args.fold_days} days ...", flush=True)
    scored = walk_forward(frame, test_start, args.fold_days, cal_days=args.cal_days)
    test = scored[(scored["date"] >= test_start) & scored["pred_lgbm"].notna()]
    table = score(test, models_in(test))
    show(table)
    intervals = interval_stats(test)
    print("P10-P90 interval coverage (target 80%): raw model -> calibrated, and the moving average's")
    iv = intervals.pivot_table(index=["crop", "horizon"], columns="model", values="coverage")
    wd = intervals[intervals["model"] == "lgbm"].set_index(["crop", "horizon"])["rel_width"]
    for (crop, h), r in iv.iterrows():
        print(f"  {crop:<9}h{int(h)}  lgbm {r.get('lgbm_raw', np.nan):.0%} -> {r.get('lgbm', np.nan):.0%}"
              f"   ma7 {r.get('ma7', np.nan):.0%}   calibrated width {wd.get((crop, h), np.nan):.0%} of price")
    champions = choose_champions(table, intervals)
    print("champions (lgbm only if it beats the best baseline's MAE by >2%)")
    for k, c in champions.items():
        print(f"  {k:<12}{c['model']:<6} lgbm/best-baseline MAE {c['vs_best_baseline']}  "
              f"(best baseline: {c['best_baseline']})  interval coverage {c['interval_coverage']}")

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"test_origins_from": test_start.date().isoformat(),
                                  "results": json.loads(table.to_json(orient="records")),
                                  "intervals": json.loads(intervals.to_json(orient="records")),
                                  "champions": champions}, indent=2))
    models_dir = None
    if not args.no_save:
        models_dir = Path(args.models_dir)
        m = save_models(frame, models_dir, cal_days=args.cal_days)
        (models_dir / "champion.json").write_text(json.dumps({
            "generated": pd.Timestamp.now().date().isoformat(),
            "rule": "lgbm if its MAE < 0.98 x the better of naive/ma7 on >= 300 backtest rows, else that baseline",
            "trained_on_targets_through": m["trained_on_targets_through"],
            "champions": champions}, indent=2))
        print(f"saved {sum(1 for v in m['models'].values() for k in v if k.startswith('q'))} models "
              f"+ champion.json to {models_dir}")
    if not args.no_mlflow:
        try:
            _log_mlflow(args, table, intervals, champions, report, models_dir)
            print(f"logged to MLflow; view with: mlflow ui --backend-store-uri sqlite:///{args.mlflow_db}")
        except ImportError:
            print("mlflow not installed; skipped tracking (pip install mlflow)")
        except Exception as e:                      # tracking must never lose a finished training run
            print(f"WARNING: MLflow logging failed ({type(e).__name__}: {str(e)[:200]}); results are in {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
