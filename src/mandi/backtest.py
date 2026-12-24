"""Score forecasters on a held-out period, per crop and horizon.

    python -m mandi.backtest                 # baselines on the last 365 days of origins
    python -m mandi.backtest --test-days 180

Any column named `pred_<model>` in the frame is scored like the baselines (`base_*`), which is how
the LightGBM models will plug in later. Every model is scored on the rows where it has a
prediction; `vs_naive` compares MAE against the naive forecast on those same rows.

  WAPE      sum|error| / sum|actual|            (lower is better)
  vs_naive  model MAE / naive MAE               (< 1 beats "tomorrow = today")
  vs_ma7    model MAE / 7-day moving-average MAE (the bar to beat: it is the best baseline)
  dir       share of moves whose direction was called right (blank for naive)
  clean     WAPE again, excluding days flagged suspect (origin or target)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .features import BASELINES, build_frame


def _wape(err: pd.Series, actual: pd.Series) -> float:
    d = actual.abs().sum()
    return float(err.abs().sum() / d) if d else np.nan


def score(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for (crop, h), g in frame.groupby(["commodity_key", "horizon"]):
        for m in models:
            s = g[g[m].notna()]
            if s.empty:
                continue
            err = s[m] - s["target"]
            naive_mae = (s["base_naive"] - s["target"]).abs().mean()
            ma7_mae = (s["base_ma7"] - s["target"]).abs().mean()
            move = s["target"] - s["base_naive"]
            moved = move != 0
            direction = (np.sign(s[m] - s["base_naive"])[moved] == np.sign(move[moved])).mean() \
                if m != "base_naive" and moved.any() else np.nan
            ok = s[~(s["suspect_origin"] | s["suspect_target"])]
            rows.append({
                "crop": crop, "horizon": int(h), "model": m.replace("base_", "").replace("pred_", ""),
                "n": len(s), "wape": _wape(err, s["target"]), "mae": float(err.abs().mean()),
                "vs_naive": float(err.abs().mean() / naive_mae) if naive_mae else np.nan,
                "vs_ma7": float(err.abs().mean() / ma7_mae) if ma7_mae else np.nan,
                "dir": float(direction) if direction == direction else np.nan,
                "wape_clean": _wape(ok[m] - ok["target"], ok["target"]) if len(ok) else np.nan,
            })
    return pd.DataFrame(rows)


def models_in(frame: pd.DataFrame) -> list[str]:
    """Point-forecast columns; interval columns (pred_x_p10, pred_x_p90) are scored separately."""
    return [c for c in BASELINES if c in frame] + sorted(
        c for c in frame if c.startswith("pred_") and not re.search(r"_p\d+$", c))


def show(table: pd.DataFrame, out=print) -> None:
    out(f"{'crop':<9}{'h':>2}  {'model':<10}{'n':>7}{'WAPE':>8}{'MAE':>8}{'vs_naive':>10}{'vs_ma7':>8}{'dir':>7}{'clean':>8}")
    for crop, sub in table.groupby("crop"):
        for _, r in sub.sort_values(["horizon", "wape"]).iterrows():
            d = "" if np.isnan(r["dir"]) else f"{r['dir']:.0%}"
            out(f"{crop:<9}{int(r['horizon']):>2}  {r['model']:<10}{int(r['n']):>7}{r['wape']:>8.1%}"
                f"{r['mae']:>8.0f}{r['vs_naive']:>10.2f}{r['vs_ma7']:>8.2f}{d:>7}{r['wape_clean']:>8.1%}")
        out("")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 7])
    ap.add_argument("--test-days", type=int, default=365, help="score origins in the last N days")
    ap.add_argument("--out", default="data/reports/baselines.json")
    args = ap.parse_args(argv)
    daily = pd.read_parquet(args.daily)
    frame = build_frame(daily, tuple(args.horizons))
    cutoff = daily["date"].max() - pd.Timedelta(days=args.test_days)
    test = frame[frame["date"] > cutoff]
    table = score(test, models_in(test))
    show(table)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "test_origins_after": cutoff.date().isoformat(),
        "results": json.loads(table.to_json(orient="records"))}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
