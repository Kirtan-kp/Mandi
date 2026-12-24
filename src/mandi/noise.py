"""Where does a crop's day-to-day noise come from?

    python -m mandi.noise                 # onion, potato, tomato
    python -m mandi.noise --crops onion --worst 25

Reads data/clean/daily_prices.parquet. For each day compares modal price with the centred
15-day median of its own series, then shows the spread of that ratio, which markets carry the
outliers, and the worst examples, so we can tell a unit mix-up (ratios cluster near 0.5, 2, 5)
from genuine volatility (a smooth drift) before adding a rule.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def add_ratio(daily: pd.DataFrame, window: int = 15, min_periods: int = 5) -> pd.DataFrame:
    d = daily.sort_values(["commodity_key", "market_key", "date"]).copy()
    med = d.groupby(["commodity_key", "market_key"])["modal_price"].transform(
        lambda s: s.rolling(window, center=True, min_periods=min_periods).median())
    d["ratio"] = d["modal_price"] / med
    return d.dropna(subset=["ratio"])


def summarize(d: pd.DataFrame, lo: float = 0.67, hi: float = 1.5) -> dict:
    off = (d["ratio"] < lo) | (d["ratio"] > hi)
    q = d["ratio"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(2).to_dict()
    bins = pd.cut(d.loc[off, "ratio"], [0, 0.2, 0.33, 0.5, 0.67, 1.5, 2, 3, 5, 8, np.inf]).value_counts().sort_index()
    return {
        "days": len(d), "off_share": float(off.mean()), "quantiles": q,
        "off_bins": {str(k): int(v) for k, v in bins.items() if v},
        "by_market": d.assign(off=off).groupby("market_key")["off"].agg(["mean", "sum", "size"])
                       .sort_values("mean", ascending=False),
        "worst": d.assign(dev=(np.log(d["ratio"])).abs()).sort_values("dev", ascending=False),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", default="data/clean/daily_prices.parquet")
    ap.add_argument("--crops", nargs="+", default=["onion", "potato", "tomato"])
    ap.add_argument("--worst", type=int, default=12)
    args = ap.parse_args(argv)
    d = add_ratio(pd.read_parquet(args.daily))
    for crop in args.crops:
        sub = d[d["commodity_key"] == crop]
        if sub.empty:
            print(f"{crop}: no data\n")
            continue
        s = summarize(sub)
        print(f"== {crop}: {s['days']:,} days; {s['off_share']:.1%} sit outside 0.67x-1.5x of their 15-day median")
        print("   ratio quantiles:", s["quantiles"])
        print("   outlier ratio bins:", s["off_bins"])
        print("   markets with most outliers (share, count, days):")
        for m, r in s["by_market"].head(6).iterrows():
            print(f"      {m:<22}{r['mean']:>7.1%}{int(r['sum']):>6}{int(r['size']):>7}")
        print("   worst days:")
        for _, r in s["worst"].head(args.worst).iterrows():
            print(f"      {r['market_key']:<18}{r['date']:%Y-%m-%d}  ratio {r['ratio']:>5.2f}  "
                  f"min/modal/max {r['min_price']:.0f}/{r['modal_price']:.0f}/{r['max_price']:.0f}  "
                  f"rows {int(r['n_rows'])} varieties {int(r['n_varieties'])}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
