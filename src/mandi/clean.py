"""Raw -> clean daily prices, with a quarantine for rows that fail validation.

    python -m mandi.clean

Reads   data/raw (landed rows) and config/selected_series.yaml (which markets/crops matter)
Writes  data/clean/daily_prices.parquet    one row per market, crop and day
        data/quarantine/quarantine.parquet rejected rows, each with a reason code
        data/reports/validation_report.json counts for the README and for monitoring

Conflict rule (documented, and counted in the report): the source often has several price
entries for the same market, crop and day (re-submissions, different lots). They are pooled
across variety and grade and the MEDIAN is used, so one bad entry cannot drag the day's price.
`n_rows` and `n_distinct_modal` stay on every output row so nothing is hidden.
Known limitation: pooling varieties means a day where only a premium variety reported reads
higher. Variety-level series are a later refinement.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import yaml

from .landing import read_raw
from .normalize import add_keys, load_aliases, make_key
from .validation import basic_reasons, unit_jump_mask


def load_selection(path: str | Path = "config/selected_series.yaml") -> dict[str, list[str]]:
    doc = yaml.safe_load(Path(path).read_text())
    return {c: [m["market"] for m in markets] for c, markets in doc["series"].items()}


def clean(
    raw: pd.DataFrame,
    selection: dict[str, list[str]],
    aliases: dict[str, dict[str, str]],
    state: str,
    jump_ratio: float = 8.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (daily, quarantine, report)."""
    df = add_keys(raw, aliases)
    df = df[df["state_key"] == make_key(state)]
    pairs = [(c, m) for c, markets in selection.items() for m in markets]
    in_scope_mask = pd.MultiIndex.from_frame(df[["commodity_key", "market_key"]]).isin(pairs)
    scoped = df[in_scope_mask].copy()

    scoped["reason"] = basic_reasons(scoped)
    ok = scoped["reason"] == ""
    jump = pd.Series(False, index=scoped.index)
    jump.loc[ok] = unit_jump_mask(scoped[ok], jump_ratio)
    scoped.loc[jump, "reason"] = "price_unit_jump"

    quarantine = scoped[scoped["reason"] != ""].copy()
    valid = scoped[scoped["reason"] == ""]

    keys = ["commodity_key", "market_key", "arrival_date"]
    daily = valid.groupby(keys, sort=True).agg(
        modal_price=("modal_price", "median"),
        min_price=("min_price", "median"),
        max_price=("max_price", "median"),
        n_rows=("modal_price", "size"),
        n_distinct_modal=("modal_price", "nunique"),
        modal_low=("modal_price", "min"),
        modal_high=("modal_price", "max"),
    ).reset_index()
    district = valid.groupby("market_key")["district"].agg(
        lambda s: s.mode().iat[0] if s.notna().any() else None)
    daily["district"] = daily["market_key"].map(district)
    daily["date"] = pd.to_datetime(daily["arrival_date"])
    daily = daily.drop(columns="arrival_date")
    daily = daily[["commodity_key", "market_key", "district", "date", "modal_price", "min_price",
                   "max_price", "n_rows", "n_distinct_modal", "modal_low", "modal_high"]]

    n_scope = len(scoped)
    by_reason = quarantine["reason"].value_counts().to_dict()
    by_commodity = (quarantine.groupby("commodity_key").size()
                    / scoped.groupby("commodity_key").size()).dropna().round(4).to_dict()
    conflict_days = int((daily["n_distinct_modal"] > 1).sum())
    report = {
        "state": state,
        "generated": dt.date.today().isoformat(),
        "jump_ratio": jump_ratio,
        "rows_in_state": int(len(df)),
        "rows_in_scope": int(n_scope),
        "rows_out_of_scope": int(len(df) - n_scope),
        "rows_quarantined": int(len(quarantine)),
        "quarantine_rate": round(len(quarantine) / n_scope, 5) if n_scope else 0.0,
        "quarantine_by_reason": {k: int(v) for k, v in by_reason.items()},
        "quarantine_rate_by_commodity": {k: float(v) for k, v in by_commodity.items()},
        "rows_valid": int(len(valid)),
        "daily_rows": int(len(daily)),
        "rows_collapsed_into_days": int(len(valid) - len(daily)),
        "price_conflict_days": conflict_days,
        "price_conflict_share": round(conflict_days / len(daily), 5) if len(daily) else 0.0,
        "series": int(daily.groupby(["commodity_key", "market_key"]).ngroups),
    }
    return daily, quarantine, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--selection", default="config/selected_series.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--aliases", default="config/aliases.yaml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--jump-ratio", type=float, default=8.0)
    args = ap.parse_args(argv)

    scope = yaml.safe_load(open(args.scope))
    raw = read_raw(args.raw_root)
    if raw.empty:
        print("no raw data; run mandi.backfill first")
        return 1
    daily, quarantine, report = clean(
        raw, load_selection(args.selection), load_aliases(args.aliases), scope["state"], args.jump_ratio)

    root = Path(args.data_dir)
    (root / "clean").mkdir(parents=True, exist_ok=True)
    (root / "quarantine").mkdir(parents=True, exist_ok=True)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    daily.to_parquet(root / "clean" / "daily_prices.parquet", index=False)
    quarantine.to_parquet(root / "quarantine" / "quarantine.parquet", index=False)
    (root / "reports" / "validation_report.json").write_text(json.dumps(report, indent=2))

    print(f"rows in scope        {report['rows_in_scope']:>10,}   (ignored: {report['rows_out_of_scope']:,} other markets/crops)")
    print(f"quarantined          {report['rows_quarantined']:>10,}   ({report['quarantine_rate']:.2%})")
    for reason, n in report["quarantine_by_reason"].items():
        print(f"    {reason:<20} {n:>8,}")
    print(f"valid rows           {report['rows_valid']:>10,}")
    print(f"daily price rows     {report['daily_rows']:>10,}   across {report['series']} series")
    print(f"days with conflicting prices (median used): {report['price_conflict_days']:,} "
          f"({report['price_conflict_share']:.1%})")
    print(f"\nwrote {root / 'clean' / 'daily_prices.parquet'}, quarantine/quarantine.parquet, "
          f"reports/validation_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
