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
higher. `--aggregate` offers alternatives (faq_first, dominant_variety, dominant);
`python -m mandi.compare` scores them by how noisy each crop's daily series becomes.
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
from .suspect import flag_suspect
from .validation import basic_reasons, unit_jump_mask


def load_selection(path: str | Path = "config/selected_series.yaml") -> dict[str, list[str]]:
    doc = yaml.safe_load(Path(path).read_text())
    return {c: [m["market"] for m in markets] for c, markets in doc["series"].items()}


STRATEGIES = ("median_all", "faq_first", "dominant_variety", "dominant")
KEYS = ["commodity_key", "market_key", "arrival_date"]


def prepare(raw, selection, aliases, state, jump_ratio=8.0, modal_tol=0.10):
    """Scope, validate and split. Returns (rows_in_state, scoped_with_reason, valid, quarantine)."""
    df = add_keys(raw, aliases)
    df = df[df["state_key"] == make_key(state)]
    pairs = [(c, m) for c, markets in selection.items() for m in markets]
    in_scope_mask = pd.MultiIndex.from_frame(df[["commodity_key", "market_key"]]).isin(pairs)
    scoped = df[in_scope_mask].copy()

    scoped["reason"] = basic_reasons(scoped, tol=modal_tol)
    ok = scoped["reason"] == ""
    jump = pd.Series(False, index=scoped.index)
    jump.loc[ok] = unit_jump_mask(scoped[ok], jump_ratio)
    scoped.loc[jump, "reason"] = "price_unit_jump"

    quarantine = scoped[scoped["reason"] != ""].copy()
    valid = scoped[scoped["reason"] == ""]
    return len(df), scoped, valid, quarantine


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.casefold().str.strip()


def select_rows(valid: pd.DataFrame, strategy: str = "median_all") -> pd.DataFrame:
    """Which valid rows feed the daily price.

    median_all        every row (pooled across variety and grade)
    faq_first         on a day where any FAQ-grade row exists use only those rows
    dominant_variety  only the market's most frequently reported variety
    dominant          only the market's most frequent variety + grade combination
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown aggregate strategy {strategy!r}; choose from {STRATEGIES}")
    if strategy == "median_all" or valid.empty:
        return valid
    grade = _norm(valid["grade"])
    if strategy == "faq_first":
        is_faq = grade == "faq"
        has_faq = is_faq.groupby([valid[k] for k in KEYS]).transform("any")
        return valid[~has_faq | is_faq]
    tag = _norm(valid["variety"]) if strategy == "dominant_variety" else _norm(valid["variety"]) + "|" + grade
    tmp = valid[["commodity_key", "market_key"]].copy()
    tmp["_tag"] = tag
    counts = tmp.groupby(["commodity_key", "market_key", "_tag"]).size().reset_index(name="n")
    top = (counts.sort_values(["n", "_tag"], ascending=[False, True])
                 .drop_duplicates(["commodity_key", "market_key"]))
    keep = pd.MultiIndex.from_frame(tmp).isin(pd.MultiIndex.from_frame(top[["commodity_key", "market_key", "_tag"]]))
    return valid[keep]


def aggregate_days(used: pd.DataFrame) -> pd.DataFrame:
    daily = used.groupby(KEYS, sort=True).agg(
        modal_price=("modal_price", "median"),
        min_price=("min_price", "median"),
        max_price=("max_price", "median"),
        n_rows=("modal_price", "size"),
        n_distinct_modal=("modal_price", "nunique"),
        n_varieties=("variety", "nunique"),
        modal_low=("modal_price", "min"),
        modal_high=("modal_price", "max"),
    ).reset_index()
    district = used.groupby("market_key")["district"].agg(
        lambda s: s.mode().iat[0] if s.notna().any() else None)
    daily["district"] = daily["market_key"].map(district)
    daily["date"] = pd.to_datetime(daily["arrival_date"])
    daily = daily.drop(columns="arrival_date")
    return daily[["commodity_key", "market_key", "district", "date", "modal_price", "min_price",
                  "max_price", "n_rows", "n_distinct_modal", "n_varieties", "modal_low", "modal_high"]]


def clean(
    raw: pd.DataFrame,
    selection: dict[str, list[str]],
    aliases: dict[str, dict[str, str]],
    state: str,
    jump_ratio: float = 8.0,
    modal_tol: float = 0.10,
    aggregate: str = "median_all",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (daily, quarantine, report)."""
    n_state, scoped, valid, quarantine = prepare(raw, selection, aliases, state, jump_ratio, modal_tol)
    used = select_rows(valid, aggregate)
    daily = flag_suspect(aggregate_days(used))
    sus = daily[daily["suspect_reason"] != ""]

    n_scope = len(scoped)
    by_reason = quarantine["reason"].value_counts().to_dict()
    by_commodity = (quarantine.groupby("commodity_key").size()
                    / scoped.groupby("commodity_key").size()).dropna().round(4).to_dict()
    conflict_days = int((daily["n_distinct_modal"] > 1).sum())
    report = {
        "state": state,
        "generated": dt.date.today().isoformat(),
        "aggregate": aggregate,
        "jump_ratio": jump_ratio,
        "modal_tol": modal_tol,
        "rows_in_state": int(n_state),
        "rows_in_scope": int(n_scope),
        "rows_out_of_scope": int(n_state - n_scope),
        "rows_quarantined": int(len(quarantine)),
        "quarantine_rate": round(len(quarantine) / n_scope, 5) if n_scope else 0.0,
        "quarantine_by_reason": {k: int(v) for k, v in by_reason.items()},
        "quarantine_rate_by_commodity": {k: float(v) for k, v in by_commodity.items()},
        "rows_valid": int(len(valid)),
        "rows_not_used": int(len(valid) - len(used)),
        "daily_rows": int(len(daily)),
        "rows_collapsed_into_days": int(len(used) - len(daily)),
        "price_conflict_days": conflict_days,
        "price_conflict_share": round(conflict_days / len(daily), 5) if len(daily) else 0.0,
        "suspect_days": int(len(sus)),
        "suspect_share": round(len(sus) / len(daily), 5) if len(daily) else 0.0,
        "suspect_by_reason": {k: int(v) for k, v in sus["suspect_reason"].value_counts().items()},
        "suspect_share_by_commodity": {k: float(v) for k, v in
                                       (sus.groupby("commodity_key").size()
                                        / daily.groupby("commodity_key").size()).dropna().round(4).items()},
        "series": int(daily.groupby(["commodity_key", "market_key"]).ngroups),
    }
    return daily, quarantine, report


def run_clean(raw_root, selection_path, scope_path, aliases_path, out_dir,
              jump_ratio: float = 8.0, modal_tol: float = 0.10, aggregate: str = "median_all") -> dict | None:
    """Raw -> clean + quarantine + report under out_dir. Returns the report (None if there is no raw data)."""
    scope = yaml.safe_load(open(scope_path))
    raw = read_raw(raw_root)
    if raw.empty:
        return None
    daily, quarantine, report = clean(
        raw, load_selection(selection_path), load_aliases(aliases_path), scope["state"],
        jump_ratio, modal_tol, aggregate)
    root = Path(out_dir)
    for sub in ("clean", "quarantine", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    daily.to_parquet(root / "clean" / "daily_prices.parquet", index=False)
    quarantine.to_parquet(root / "quarantine" / "quarantine.parquet", index=False)
    (root / "reports" / "validation_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--selection", default="config/selected_series.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--aliases", default="config/aliases.yaml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--jump-ratio", type=float, default=8.0)
    ap.add_argument("--aggregate", choices=STRATEGIES, default="median_all",
                    help="how several entries for one market/crop/day become one price "
                         "(compare them with: python -m mandi.compare)")
    ap.add_argument("--modal-tol", type=float, default=0.10,
                    help="how far modal may sit outside [min, max] before the row is quarantined")
    args = ap.parse_args(argv)

    report = run_clean(args.raw_root, args.selection, args.scope, args.aliases, args.data_dir,
                       args.jump_ratio, args.modal_tol, args.aggregate)
    if report is None:
        print("no raw data; run mandi.backfill first")
        return 1
    root = Path(args.data_dir)
    print(f"rows in scope        {report['rows_in_scope']:>10,}   (ignored: {report['rows_out_of_scope']:,} other markets/crops)")
    print(f"quarantined          {report['rows_quarantined']:>10,}   ({report['quarantine_rate']:.2%})")
    for reason, n in report["quarantine_by_reason"].items():
        print(f"    {reason:<20} {n:>8,}")
    print(f"valid rows           {report['rows_valid']:>10,}"
          + (f"   ({report['rows_not_used']:,} not used by '{args.aggregate}')" if report["rows_not_used"] else ""))
    print(f"daily price rows     {report['daily_rows']:>10,}   across {report['series']} series")
    print(f"days with conflicting prices (median used): {report['price_conflict_days']:,} "
          f"({report['price_conflict_share']:.1%})")
    print(f"suspect days (kept, flagged): {report['suspect_days']:,} ({report['suspect_share']:.1%})  "
          f"{report['suspect_by_reason']}")
    for crop, share in sorted(report["suspect_share_by_commodity"].items(), key=lambda kv: -kv[1]):
        print(f"    {crop:<10}{share:>7.1%}")
    print(f"\nwrote {root / 'clean' / 'daily_prices.parquet'}, quarantine/quarantine.parquet, "
          f"reports/validation_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
