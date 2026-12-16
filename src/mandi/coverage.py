"""Rank markets by reporting coverage to choose the project scope from real data.

    python -m mandi.coverage

Writes data/reports/coverage.csv and prints the recommended markets per commodity,
plus commodity names in the state that matched nothing in scope (to extend aliases.yaml).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from .landing import read_raw
from .normalize import add_keys, load_aliases, make_key


def series_coverage(df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Per (market, commodity): days reported, coverage share, longest gap, last report."""
    if df.empty:
        return pd.DataFrame()
    end = max(df["arrival_date"])
    start = end - pd.Timedelta(days=window_days - 1).to_pytimedelta()
    df = df[(df["arrival_date"] >= start) & (df["arrival_date"] <= end)]
    rows = []
    for (market, commodity), g in df.groupby(["market_key", "commodity_key"]):
        days = sorted(set(g["arrival_date"]))
        gaps = [(b - a).days - 1 for a, b in zip(days, days[1:])]
        rows.append({
            "market_key": market,
            "commodity_key": commodity,
            "district": g["district"].mode().iat[0] if g["district"].notna().any() else None,
            "days_reported": len(days),
            "coverage": round(len(days) / window_days, 3),
            "longest_gap_days": max(gaps) if gaps else 0,
            "first": days[0],
            "last": days[-1],
            "days_since_last": (end - days[-1]).days,
        })
    return pd.DataFrame(rows).sort_values(["commodity_key", "coverage"], ascending=[True, False])


def recommend(cov: pd.DataFrame, commodities: list[str], min_cov: float, per_commodity: int) -> pd.DataFrame:
    keep = cov[cov["commodity_key"].isin(commodities) & (cov["coverage"] >= min_cov)]
    return keep.groupby("commodity_key", group_keys=False).head(per_commodity)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--aliases", default="config/aliases.yaml")
    ap.add_argument("--out", default="data/reports/coverage.csv")
    args = ap.parse_args(argv)

    scope = yaml.safe_load(open(args.scope))
    sel = scope["selection"]
    aliases = load_aliases(args.aliases)
    wanted = [make_key(c, aliases["commodity"]) for c in scope["commodities"]]

    raw = read_raw(args.raw_root)
    if raw.empty:
        print("no raw data found; run mandi.backfill first")
        return 1
    raw = add_keys(raw, aliases)
    raw = raw[raw["state_key"] == make_key(scope["state"])]
    # one price record per market/commodity/day is enough for coverage
    day_level = raw.drop_duplicates(["market_key", "commodity_key", "arrival_date"])
    cov = series_coverage(day_level, sel["window_days"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(args.out, index=False)

    rec = recommend(cov, wanted, sel["min_coverage"], sel["markets_per_commodity"])
    print(f"Wrote {args.out} ({len(cov)} series)\n")
    for commodity, g in rec.groupby("commodity_key"):
        print(f"== {commodity}: {len(g)} markets with coverage >= {sel['min_coverage']}")
        print(g[["market_key", "district", "coverage", "longest_gap_days", "days_since_last"]].to_string(index=False))
        print()
    missing = [c for c in wanted if c not in set(rec["commodity_key"])]
    if missing:
        print(f"No qualifying markets for: {missing}. Lower min_coverage or check aliases.")

    unmatched = sorted(set(day_level["commodity_key"].dropna()) - set(wanted))
    print(f"\nOther commodity names seen in {scope['state']} (candidates for aliases): {unmatched[:40]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
