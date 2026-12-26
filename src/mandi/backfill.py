"""Land data from a source into the raw zone, one day at a time.

    python -m mandi.backfill --source datagov_variety --start 2023-12-01
    python -m mandi.backfill --source datagov_variety              # last 3 days (daily update)
    python -m mandi.backfill --source history_bulk --start 2023-01-01

Resumable: days already landed are skipped (except the most recent --refresh-days, which are
re-fetched because mandis report late). Stop with Ctrl+C any time and rerun to continue.
A day that fails is recorded and retried on the next run; 5 failures in a row stop the run.

    --verify   asks the server how many rows each day has and re-fetches days where the stored
               count is lower (or missing). Use it to repair a backfill that lost data.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from typing import Callable

import pandas as pd
import yaml

from .landing import count_rows, has_day, write_raw
from .sources import load_sources
from .sources.base import Source, SourceError


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def land(
    src: Source,
    start: dt.date | None,
    end: dt.date | None,
    state: str | None,
    raw_root: str,
    refresh_days: int = 3,
    progress: Callable[[str], None] = lambda msg: print(msg, flush=True),
    max_consecutive_failures: int = 5,
    verify: bool = False,
    today: dt.date | None = None,
) -> tuple[int, int, list[dt.date]]:
    """Returns (rows_landed, day_files_written, failed_days)."""
    rows = files = 0
    failed: list[dt.date] = []

    if not hasattr(src, "fetch_day"):  # bulk files: one pass over the file
        for frame in src.fetch(start=start, end=end, state=state):
            rows += len(frame)
            files += write_raw(frame, raw_root)
        return rows, files, failed

    today = today or dt.date.today()
    end = end or today
    start = start or end - dt.timedelta(days=refresh_days - 1)
    refresh_from = today - dt.timedelta(days=refresh_days)
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    consecutive = skipped = 0
    for i, day in enumerate(days, 1):
        try:
            if day <= refresh_from:
                have = count_rows(raw_root, src.name, day) if has_day(raw_root, src.name, day) else 0
                if verify:
                    expected = src.count_day(day, state)
                    if expected is not None and have >= expected:
                        skipped += 1  # stored day is complete (or the server says it is empty)
                        if skipped % 25 == 0:
                            progress(f"[{i}/{len(days)}] {day} ... {skipped} complete days checked so far")
                        continue
                    progress(f"[{i}/{len(days)}] {day} stored {have}, server has {expected}; fetching")
                elif have:
                    skipped += 1
                    if skipped % 100 == 0:
                        progress(f"[{i}/{len(days)}] {day} ... {skipped} already-landed days skipped")
                    continue
            frames = list(src.fetch_day(day, state))  # whole day first, then write
            n = sum(len(f) for f in frames)
            if frames:  # the complete day, as received: overwrite, never merge or dedupe
                write_raw(pd.concat(frames, ignore_index=True), raw_root, replace=True)
        except SourceError as exc:
            failed.append(day)
            consecutive += 1
            progress(f"[{i}/{len(days)}] {day} FAILED: {exc}")
            if consecutive >= max_consecutive_failures:
                raise SourceError(f"{consecutive} days failed in a row, stopping. Last error: {exc}")
            continue
        consecutive = 0
        rows += n
        files += 1 if n else 0
        progress(f"[{i}/{len(days)}] {day} {n} rows")
    return rows, files, failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=_date)
    ap.add_argument("--end", type=_date)
    ap.add_argument("--state", help="defaults to state in config/scope.yaml")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--refresh-days", type=int, default=3,
                    help="always re-fetch this many most recent days (default 3)")
    ap.add_argument("--verify", action="store_true",
                    help="compare stored day counts with the server and re-fetch short/missing days")
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    args = ap.parse_args(argv)

    sources = load_sources(args.config)
    if args.source not in sources:
        raise SystemExit(f"unknown source {args.source!r}; have {sorted(sources)}")
    state = args.state or yaml.safe_load(open(args.scope))["state"]
    try:
        rows, files, failed = land(sources[args.source], args.start, args.end, state,
                                   args.raw_root, args.refresh_days, verify=args.verify)
    except SourceError as exc:
        print(f"source failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted; rerun the same command to resume", file=sys.stderr)
        return 130
    print(f"\nlanded {rows} rows into {files} day-files under {args.raw_root}")
    if failed:
        print(f"{len(failed)} days failed (rerun to retry): {[d.isoformat() for d in failed[:10]]}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
