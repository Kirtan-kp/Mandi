"""Is there pre-Nov-2025 history in this resource, and which filter spelling reaches it?

    python -m mandi.probe_legacy

About 16 small requests. Never prints your key. Paste the whole output back.
"""
from __future__ import annotations

import argparse

from .inspect_api import _dates, _pick
from .sources import load_sources
from .sources.base import SourceError

TESTS = [
    ("oldest overall (sort asc, no filter)", {"sort[Arrival_Date]": "asc"}),
    ("State.keyword=Maharashtra", {"filters[State.keyword]": "Maharashtra"}),
    ("State.keyword=Maharashtra, oldest", {"filters[State.keyword]": "Maharashtra", "sort[Arrival_Date]": "asc"}),
    ("state.keyword=Maharashtra + commodity.keyword=Mataki",
     {"filters[state.keyword]": "Maharashtra", "filters[commodity.keyword]": "Mataki"}),
    ("market.keyword=Malegaon (no state)", {"filters[market.keyword]": "Malegaon"}),
    ("Market.keyword=Malegaon", {"filters[Market.keyword]": "Malegaon"}),
    ("commodity.keyword=Mataki", {"filters[commodity.keyword]": "Mataki"}),
    ("Commodity.keyword=Mataki", {"filters[Commodity.keyword]": "Mataki"}),
    ("district.keyword=Nashik, oldest", {"filters[district.keyword]": "Nashik", "sort[Arrival_Date]": "asc"}),
    ("Arrival_Date=21/03/2006 (all India)", {"filters[Arrival_Date]": "21/03/2006"}),
    ("arrival_date.keyword=21/03/2006 (all India)", {"filters[arrival_date.keyword]": "21/03/2006"}),
    ("Arrival_Date=15/03/2024 (all India)", {"filters[Arrival_Date]": "15/03/2024"}),
    ("Arrival_Date=15/03/2024 + state.keyword=MP",
     {"filters[Arrival_Date]": "15/03/2024", "filters[state.keyword]": "Madhya Pradesh"}),
    ("Arrival_Date=15/03/2024 + State.keyword=MP",
     {"filters[Arrival_Date]": "15/03/2024", "filters[State.keyword]": "Madhya Pradesh"}),
    ("Arrival_Date=15/03/2025 (all India)", {"filters[Arrival_Date]": "15/03/2025"}),
    ("Arrival_Date=31/10/2025 (all India)", {"filters[Arrival_Date]": "31/10/2025"}),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--source", default="datagov_variety")
    args = ap.parse_args(argv)
    src = load_sources(args.config)[args.source]

    for label, extra in TESTS:
        try:
            p = src._get({"limit": 3, **extra})
        except SourceError as exc:
            print(f"{label:<52} ERROR {exc}")
            continue
        recs = p.get("records") or []
        style = ""
        if recs:
            style = "Capitalized" if any(k[:1].isupper() for k in recs[0]) else "lowercase"
        print(f"{label:<52} total={p.get('total')} returned={len(recs)} keys={style or '-'} dates={_dates(recs)}")
        if recs:
            print("    ", _pick(recs[0]))
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
