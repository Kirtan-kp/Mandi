"""LightGBM quantile models, walk-forward backtest and MLflow tracking.

    python -m mandi.train                      # backtest last 365 days, retrain every 90 days
    python -m mandi.train --no-mlflow --no-save

Per crop and horizon, three models (P10, P50, P90) predict log(target / last price). Features come
from mandi.features. Walk-forward: for each test fold the models are trained only on rows whose
TARGET day is before the fold starts, so nothing the model learns was unknown at forecast time.

Adds to the frame: pred_lgbm (P50), pred_lgbm_p10, pred_lgbm_p90. Point accuracy is scored with
the baselines (mandi.backtest); intervals get coverage (target 80%) and relative width.

Finally trains on everything and saves data/models/<crop>_h<h>_q<q>.txt + manifest.json, which
the serving layer will load.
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


def walk_forward(frame: pd.DataFrame, test_start: pd.Timestamp, fold_days: int = 90,
                 params: dict | None = None, min_train: int = MIN_TRAIN) -> pd.DataFrame:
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
                out.append(predict_quantiles(fit_quantiles(train, params), test))
            start = end
    preds = pd.concat(out) if out else pd.DataFrame(columns=["pred_lgbm_p10", "pred_lgbm", "pred_lgbm_p90"])
    return frame.join(preds)


def interval_stats(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = frame.dropna(subset=["pred_lgbm_p10", "pred_lgbm_p90"])
    for (crop, h), g in d.groupby(["commodity_key", "horizon"]):
        rows.append({"crop": crop, "horizon": int(h), "n": len(g),
                     "coverage": float(((g["target"] >= g["pred_lgbm_p10"]) & (g["target"] <= g["pred_lgbm_p90"])).mean()),
                     "rel_width": float(((g["pred_lgbm_p90"] - g["pred_lgbm_p10"]) / g["last"]).median())})
    return pd.DataFrame(rows)


def save_models(frame: pd.DataFrame, out_dir: Path, params: dict | None = None,
                min_train: int = MIN_TRAIN) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = add_market_code(frame)
    manifest = {"features": COLS, "quantiles": list(QUANTILES), "models": {}, "trained_on_targets_through":
                frame["target_date"].max().date().isoformat()}
    for (crop, h), g in frame.groupby(["commodity_key", "horizon"]):
        if len(g) < min_train:
            continue
        markets = {m: int(c) for m, c in g.groupby("market_key")["market_code"].first().items()}
        for q, model in fit_quantiles(g, params).items():
            name = f"{crop}_h{int(h)}_q{int(q * 100)}.txt"
            model.booster_.save_model(str(out_dir / name))
            manifest["models"].setdefault(f"{crop}_h{int(h)}", {"markets": markets})[f"q{int(q * 100)}"] = name
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _log_mlflow(args, table, intervals, report_path: Path, models_dir: Path | None) -> None:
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
        for _, r in intervals.iterrows():
            mlflow.log_metric(f"{r['crop']}_h{int(r['horizon'])}_coverage", r["coverage"])
        mlflow.log_artifact(str(report_path))
        if models_dir is not None and models_dir.exists():
            mlflow.log_artifacts(str(models_dir), artifact_path="models")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 7])
    ap.add_argument("--test-days", type=int, default=365)
    ap.add_argument("--fold-days", type=int, default=90)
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
    scored = walk_forward(frame, test_start, args.fold_days)
    test = scored[(scored["date"] >= test_start) & scored["pred_lgbm"].notna()]
    table = score(test, models_in(test))
    show(table)
    intervals = interval_stats(test)
    print("interval (P10-P90, target coverage 80%)")
    for _, r in intervals.iterrows():
        print(f"  {r['crop']:<9}h{int(r['horizon'])}  coverage {r['coverage']:.0%}  width {r['rel_width']:.0%} of price")

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"test_origins_from": test_start.date().isoformat(),
                                  "results": json.loads(table.to_json(orient="records")),
                                  "intervals": json.loads(intervals.to_json(orient="records"))}, indent=2))
    models_dir = None
    if not args.no_save:
        models_dir = Path(args.models_dir)
        m = save_models(frame, models_dir)
        print(f"saved {sum(len(v) - 1 for v in m['models'].values())} models to {models_dir}")
    if not args.no_mlflow:
        try:
            _log_mlflow(args, table, intervals, report, models_dir)
            print(f"logged to MLflow; view with: mlflow ui --backend-store-uri sqlite:///{args.mlflow_db}")
        except ImportError:
            print("mlflow not installed; skipped tracking (pip install mlflow)")
        except Exception as e:                      # tracking must never lose a finished training run
            print(f"WARNING: MLflow logging failed ({type(e).__name__}: {str(e)[:200]}); results are in {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
