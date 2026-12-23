"""Rank markets by reporting coverage to choose the project scope from real data.

    python -m mandi.coverage

Writes data/reports/coverage.csv and prints the recommended markets per commodity,
plus commodity names in the state that matched nothing in scope (to extend aliases.yaml).
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
from pathlib import Path

import pandas as pd
import yaml

from .landing import read_raw
from .normalize import add_keys, load_aliases, make_key
from .sources.datagov import LEGACY_CUTOVER


def name_gaps(day_level: pd.DataFrame, cutover=LEGACY_CUTOVER, cutoff: float = 0.85):
    """Market keys that stop before the source's Nov-2025 cutover or only start after it.

    Returns (n_total, only_old, only_new, pairs) where pairs are likely renames (old, new, score).
    If these lists are long, the source renamed markets and the history is split in two.
    """
    span = day_level.groupby("market_key")["arrival_date"].agg(["min", "max"])
    only_old = sorted(span.index[span["max"] < cutover])
    only_new = sorted(span.index[span["min"] >= cutover])
    pairs = []
    for old in only_old:
        match = difflib.get_close_matches(old, only_new, n=1, cutoff=cutoff)
        if match:
            score = difflib.SequenceMatcher(None, old, match[0]).ratio()
            pairs.append((old, match[0], round(score, 3)))
    return len(span), only_old, only_new, pairs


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


def recommend(
    cov: pd.DataFrame,
    commodities: list[str],
    min_cov: float,
    per_commodity: int,
    overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Top markets per commodity. `overrides` lets thin crops (vegetables) use a lower bar."""
    overrides = overrides or {}
    parts = []
    for c in commodities:  # cov is already sorted by coverage, best first
        g = cov[(cov["commodity_key"] == c) & (cov["coverage"] >= overrides.get(c, min_cov))]
        parts.append(g.head(per_commodity))
    return pd.concat(parts) if parts else cov.iloc[0:0]


def selection_doc(rec: pd.DataFrame, state: str, window_days: int) -> dict:
    """The chosen series as a plain dict, ready to dump as YAML for the rest of the pipeline."""
    series = {}
    for c, g in rec.groupby("commodity_key"):
        series[c] = [
            {"market": r.market_key,
             "district": None if pd.isna(r.district) else str(r.district),
             "coverage": float(r.coverage)}
            for r in g.itertuples()
        ]
    return {"state": state, "generated": dt.date.today().isoformat(),
            "window_days": window_days, "series": series}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--aliases", default="config/aliases.yaml")
    ap.add_argument("--out", default="data/reports/coverage.csv")
    ap.add_argument("--write-selection", action="store_true",
                    help="write the chosen markets to --selection-out (the pipeline's scope file)")
    ap.add_argument("--selection-out", default="config/selected_series.yaml")
    args = ap.parse_args(argv)

    scope = yaml.safe_load(open(args.scope))
    sel = scope["selection"]
    aliases = load_aliases(args.aliases)
    wanted = [make_key(c, aliases["commodity"]) for c in scope["commodities"]]
    overrides = {make_key(k, aliases["commodity"]): float(v)
                 for k, v in (sel.get("min_coverage_overrides") or {}).items()}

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

    rec = recommend(cov, wanted, sel["min_coverage"], sel["markets_per_commodity"], overrides)
    print(f"Wrote {args.out} ({len(cov)} series)\n")
    for commodity, g in rec.groupby("commodity_key"):
        print(f"== {commodity}: {len(g)} markets with coverage >= {overrides.get(commodity, sel['min_coverage'])}")
        print(g[["market_key", "district", "coverage", "longest_gap_days", "days_since_last"]].to_string(index=False))
        print()
    missing = [c for c in wanted if c not in set(rec["commodity_key"])]
    if missing:
        print(f"No qualifying markets for: {missing}. Best coverage they do have:")
        for c in missing:
            best = cov[cov["commodity_key"] == c].head(3)
            if best.empty:
                print(f"  {c}: NO ROWS AT ALL under this name (check aliases.yaml, see names below)")
            else:
                print(f"  {c}: " + ", ".join(f"{r.market_key} {r.coverage}" for r in best.itertuples()))

    n_total, only_old, only_new, pairs = name_gaps(day_level)
    print(f"\nMarket names that stop before {LEGACY_CUTOVER}: {len(only_old)}; "
          f"that first appear on/after it: {len(only_new)} (of {n_total} distinct). "
          f"Long lists mean the source renamed markets.")
    for old, new, score in pairs[:15]:
        print(f"  likely rename: {old!r} -> {new!r} ({score})")
    if pairs:
        out_pairs = Path(args.out).with_name("market_rename_candidates.csv")
        pd.DataFrame(pairs, columns=["old", "new", "score"]).to_csv(out_pairs, index=False)
        print(f"  all {len(pairs)} candidates written to {out_pairs}; put confirmed ones in "
              f"config/aliases.yaml under market:")

    unmatched = sorted(set(day_level["commodity_key"].dropna()) - set(wanted))
    hints = [c for c in unmatched if any(w[:4] in c for w in wanted)]
    print(f"\nCommodity names that look related to your scope (add to aliases.yaml if they are the "
          f"same crop): {hints[:40]}")

    if args.write_selection:
        doc = selection_doc(rec, scope["state"], sel["window_days"])
        Path(args.selection_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.selection_out).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        n = sum(len(v) for v in doc["series"].values())
        print(f"\nWrote {args.selection_out}: {n} series across {len(doc['series'])} commodities. "
              f"Review it, edit by hand if you like, and commit it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
