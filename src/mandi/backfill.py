"""Land data from a source into the raw zone.

    python -m mandi.backfill --source history_bulk --start 2023-01-01 --end 2026-12-14
    python -m mandi.backfill --source datagov_variety            # latest available
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

import yaml

from .landing import write_raw
from .sources import load_sources
from .sources.base import SourceError


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def run(source_name, start, end, state, raw_root, sources_cfg="config/sources.yaml") -> tuple[int, int]:
    sources = load_sources(sources_cfg)
    if source_name not in sources:
        raise SystemExit(f"unknown source {source_name!r}; have {sorted(sources)}")
    rows = files = 0
    for frame in sources[source_name].fetch(start=start, end=end, state=state):
        rows += len(frame)
        files += write_raw(frame, raw_root)
    return rows, files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=_date)
    ap.add_argument("--end", type=_date)
    ap.add_argument("--state", help="defaults to state in config/scope.yaml")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    args = ap.parse_args(argv)

    state = args.state or yaml.safe_load(open(args.scope))["state"]
    try:
        rows, files = run(args.source, args.start, args.end, state, args.raw_root, args.config)
    except SourceError as exc:
        print(f"source failed: {exc}", file=sys.stderr)
        return 1
    print(f"landed {rows} rows into {files} day-files under {args.raw_root}")
    return 0 if rows else 2


if __name__ == "__main__":
    sys.exit(main())
