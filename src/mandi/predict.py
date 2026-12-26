"""Turn the trained champions into forecasts: one series on demand, or every series as a batch.

    python -m mandi.predict                              # all series -> data/predictions/<date>.parquet
    python -m mandi.predict --crop onion --market indore --horizon 3

Per crop and horizon the CHAMPION (data/models/champion.json) decides which forecaster answers:
lgbm (P10/P50/P90 models + calibration margin), the 7-day moving average or naive "last price",
the last two with empirical intervals. Features for the latest report come from the same code that
built the training frame (features.build_frame(live=True)), so serving cannot drift from training.

Self-healing detail: if the champion is lgbm but its model file is missing or the market was not in
training, the forecast falls back to the best baseline and says so (`degraded`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .features import build_frame, load_festivals
from .normalize import load_aliases, make_key, market_key

STALE_WARN_DAYS = 5


class ForecastError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Forecaster:
    def __init__(self, models_dir="data/models", daily_path="data/clean/daily_prices.parquet",
                 aliases_path="config/aliases.yaml", festivals_path="config/festivals.yaml",
                 today: dt.date | None = None):
        self.models_dir, self.daily_path = Path(models_dir), Path(daily_path)
        self.aliases_path, self.festivals_path = aliases_path, festivals_path
        self.today = today
        self.reload()

    # ---- loading -------------------------------------------------------------------------
    def reload(self) -> None:
        mf, ch = self.models_dir / "manifest.json", self.models_dir / "champion.json"
        if not mf.exists() or not ch.exists():
            raise FileNotFoundError(f"no trained models in {self.models_dir} (run: python -m mandi.train)")
        self.manifest = json.loads(mf.read_text())
        self.champion_doc = json.loads(ch.read_text())
        self.champions = self.champion_doc["champions"]
        self.aliases = load_aliases(self.aliases_path)
        self.horizons = sorted({int(k.rsplit("_h", 1)[1]) for k in self.manifest["models"]})
        daily = pd.read_parquet(self.daily_path)
        self.live = build_frame(daily, tuple(self.horizons), festivals=load_festivals(self.festivals_path), live=True)
        self.data_as_of = daily["date"].max().date()
        self._boosters: dict[str, object] = {}

    def _today(self) -> dt.date:
        return self.today or dt.date.today()

    # ---- catalogue -----------------------------------------------------------------------
    def crops(self) -> list[str]:
        return sorted(self.live["commodity_key"].unique())

    def markets(self, crop: str) -> list[str]:
        return sorted(self.live.loc[self.live["commodity_key"] == crop, "market_key"].unique())

    def health(self) -> dict:
        stale = (self._today() - self.data_as_of).days
        return {"status": "ok" if stale <= STALE_WARN_DAYS * 2 else "stale_data",
                "data_as_of": self.data_as_of.isoformat(), "data_age_days": stale,
                "series": int(self.live.groupby(["commodity_key", "market_key"]).ngroups),
                "champions": {m: sum(c["model"] == m for c in self.champions.values())
                              for m in ("lgbm", "ma7", "naive")},
                "models_trained_through": self.manifest["trained_on_targets_through"]}

    # ---- forecasting ---------------------------------------------------------------------
    def _booster(self, filename: str):
        if filename not in self._boosters:
            import lightgbm as lgb
            path = self.models_dir / filename
            self._boosters[filename] = lgb.Booster(model_file=str(path)) if path.exists() else None
        return self._boosters[filename]

    def _lgbm(self, row: pd.Series, entry: dict, market: str):
        code = entry["markets"].get(market)
        if code is None:
            return None, "market was not in the training data"
        boosters = [self._booster(entry[f"q{q}"]) for q in (10, 50, 90)]
        if any(b is None for b in boosters):
            return None, "model file missing"
        x = pd.DataFrame([{**{c: row[c] for c in self.manifest["features"] if c != "market_code"},
                           "market_code": code}])[self.manifest["features"]].astype(float)
        raw = np.sort([float(b.predict(x)[0]) for b in boosters])
        p10, p50, p90 = row["last"] * np.exp(raw)
        m = entry["interval"]["lgbm_margin_log"]
        return (min(p10 * np.exp(-m), p50), p50, max(p90 * np.exp(m), p50)), None

    @staticmethod
    def _baseline(row: pd.Series, name: str, interval: dict):
        center = row["base_ma7"] if name == "ma7" else row["last"]
        lo, hi = interval.get(f"{name}_log_q10"), interval.get(f"{name}_log_q90")
        if lo is None or hi is None:
            return (None, float(center), None)
        return (center * np.exp(lo), float(center), center * np.exp(hi))

    def forecast(self, crop: str, market: str, horizon: int) -> dict:
        crop_k = make_key(crop, self.aliases.get("commodity"))
        market_k = market_key(market, self.aliases.get("market"))
        if crop_k not in self.crops():
            raise ForecastError(404, f"unknown crop {crop!r}; available: {', '.join(self.crops())}")
        if market_k not in self.markets(crop_k):
            raise ForecastError(404, f"no {crop_k} forecasts for market {market!r}; available: "
                                     f"{', '.join(self.markets(crop_k))}")
        if horizon not in self.horizons:
            raise ForecastError(400, f"horizon must be one of {self.horizons} days")
        rows = self.live[(self.live["commodity_key"] == crop_k) & (self.live["market_key"] == market_k)
                         & (self.live["horizon"] == horizon)]
        if rows.empty:
            raise ForecastError(422, f"{crop_k}/{market_k} has too little price history to forecast yet")
        row = rows.iloc[0]
        key = f"{crop_k}_h{horizon}"
        champ, entry = self.champions[key], self.manifest["models"][key]
        model, warnings, degraded = champ["model"], [], False
        band = None
        if model == "lgbm":
            band, why = self._lgbm(row, entry, market_k)
            if band is None:
                model, degraded = champ["best_baseline"], True
                warnings.append(f"the usual model is unavailable ({why}); using {model} instead")
        if band is None:
            band = self._baseline(row, model, entry["interval"])
        stale = (self._today() - row["date"].date()).days
        if stale > STALE_WARN_DAYS:
            warnings.append(f"latest report is {stale} days old; the forecast is relative to that date")
        if row["target_date"].date() < self._today():
            warnings.append(f"the forecast date has already passed ({stale} days since the last report); "
                            "treat this as out of date")
        if bool(row["suspect_origin"]):
            warnings.append("the latest reported price looks like an outlier, so this forecast is less reliable")
        r = lambda v: None if v is None else round(float(v), 1)
        return {
            "crop": crop_k, "market": market_k, "horizon_days": horizon,
            "as_of": row["date"].date().isoformat(), "target_date": row["target_date"].date().isoformat(),
            "last_price": r(row["last"]),
            "forecast": {"p10": r(band[0]), "p50": r(band[1]), "p90": r(band[2])},
            "unit": "INR per quintal",
            "model": model, "degraded": degraded,
            "evidence": {"vs_best_baseline": champ["vs_best_baseline"], "backtest_wape": champ["wape"],
                         "interval_coverage": champ["interval_coverage"], "backtest_rows": champ["n"]},
            "data_age_days": stale, "warnings": warnings,
        }

    def forecast_all(self) -> pd.DataFrame:
        out = []
        for crop, market, h in self.live[["commodity_key", "market_key", "horizon"]].drop_duplicates().itertuples(index=False):
            try:
                f = self.forecast(crop, market, int(h))
            except ForecastError:
                continue
            out.append({"crop": crop, "market": market, "horizon": int(h), "as_of": f["as_of"],
                        "target_date": f["target_date"], "last_price": f["last_price"], "model": f["model"],
                        "degraded": f["degraded"], **{k: f["forecast"][k] for k in ("p10", "p50", "p90")},
                        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds")})
        return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default="data/models")
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--out-dir", default="data/predictions")
    ap.add_argument("--crop")
    ap.add_argument("--market")
    ap.add_argument("--horizon", type=int, default=1)
    args = ap.parse_args(argv)
    fc = Forecaster(args.models_dir, args.daily)
    if args.crop and args.market:
        try:
            print(json.dumps(fc.forecast(args.crop, args.market, args.horizon), indent=2))
        except ForecastError as e:
            print(f"error {e.status}: {e.message}")
            return 1
        return 0
    df = fc.forecast_all()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{dt.date.today().isoformat()}.parquet"
    df.to_parquet(path, index=False)
    print(f"{len(df)} forecasts ({df['model'].value_counts().to_dict()}), "
          f"{int(df['degraded'].sum())} degraded -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
