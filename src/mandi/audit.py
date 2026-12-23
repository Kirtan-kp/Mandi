"""Compare what is stored with what the server reports, and measure duplicate rows.

    python -m mandi.audit              # 8 sample days spread over everything landed
    python -m mandi.audit --samples 16

For each sample day it re-fetches the full day and prints:
  server    rows the server says exist
  fetched   rows actually returned
  unique    rows left after collapsing repeats of the same market/commodity/variety/grade/date
  stored    rows in our raw file (should equal `fetched`: raw keeps everything as received)
  conflicts repeat-groups whose modal price DIFFERS (kept in raw; the cleaning layer resolves them)
Never prints your key.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from .landing import count_rows
from .schema import KEY
from .sources import load_sources
from .sources.base import SourceError


def landed_days(raw_root: str | Path, source: str) -> list[dt.date]:
    files = sorted(Path(raw_root).glob(f"source={source}/year=*/*.parquet"))
    return [dt.date.fromisoformat(f.stem) for f in files]


def pick_samples(days: list[dt.date], n: int) -> list[dt.date]:
    if len(days) <= n:
        return list(days)
    idx = sorted({round(i * (len(days) - 1) / (n - 1)) for i in range(n)})
    return [days[i] for i in idx]


def audit_day(src, day: dt.date, state: str | None, raw_root: str, source: str) -> dict:
    server = src.count_day(day, state)
    frames = list(src.fetch_day(day, state))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEY + ["modal_price"])
    dups = df[df.duplicated(KEY, keep=False)]
    conflicts, examples = 0, None
    if len(dups):
        n_prices = dups.groupby(KEY, dropna=False)["modal_price"].nunique()
        bad = n_prices[n_prices > 1]
        conflicts = len(bad)
        if conflicts:
            keys = bad.index[:3].to_frame(index=False)
            examples = dups.merge(keys, on=KEY, how="inner")[
                ["market", "commodity", "variety", "grade", "min_price", "max_price", "modal_price"]
            ]
    return {
        "day": day, "server": server, "fetched": len(df),
        "unique": len(df.drop_duplicates(KEY)), "stored": count_rows(raw_root, source, day),
        "conflicts": conflicts, "examples": examples,
    }


def main(argv=None, out: Callable[[str], None] = print) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="datagov_variety")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    args = ap.parse_args(argv)

    src = load_sources(args.config)[args.source]
    state = yaml.safe_load(open(args.scope))["state"]
    days = landed_days(args.raw_root, args.source)
    if not days:
        out("no landed days found")
        return 1
    calendar = set(pd.date_range(days[0], days[-1]).date)
    missing = sorted(calendar - set(days))
    out(f"{len(days)} day-files, {days[0]} to {days[-1]}; calendar days with no file: {len(missing)} "
        f"(first few: {[d.isoformat() for d in missing[:6]]})")

    out(f"\n{'day':<12}{'server':>8}{'fetched':>9}{'unique':>8}{'stored':>8}{'conflicts':>10}  verdict")
    bad, shown_examples = 0, False
    for day in pick_samples(days, args.samples):
        try:
            r = audit_day(src, day, state, args.raw_root, args.source)
        except SourceError as exc:
            out(f"{day}  ERROR {exc}")
            bad += 1
            continue
        problems, info = [], []
        if r["server"] is not None and r["fetched"] < r["server"]:
            problems.append("SHORT FETCH")
        if r["stored"] < r["fetched"]:
            problems.append("STORE BEHIND (rerun backfill --verify)")
        if r["unique"] < r["fetched"]:
            info.append(f"{r['fetched'] - r['unique']} repeated-key rows")
        if r["conflicts"]:
            info.append(f"{r['conflicts']} groups with different prices (kept; cleaning decides)")
        bad += bool(problems)
        out(f"{r['day'].isoformat():<12}{r['server']!s:>8}{r['fetched']:>9}{r['unique']:>8}"
            f"{r['stored']:>8}{r['conflicts']:>10}  {'; '.join(problems + info) or 'ok'}")
        if r["examples"] is not None and not shown_examples:
            shown_examples = True
            out(f"   example conflicting rows on {r['day']}:")
            for line in r["examples"].to_string(index=False).splitlines():
                out("   " + line)
    out("\nDone." if not bad else f"\nDone. {bad} sample day(s) need attention.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
