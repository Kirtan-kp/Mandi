"""Find which filter syntax returns EXACT one-day results, and how deep paging can go.

    python -m mandi.probe_filters

About 25 small requests (a few minutes if the server is slow). Never prints your key.
Paste the whole output back.
"""
from __future__ import annotations

import argparse
import datetime as dt

import yaml

from .inspect_api import _dates
from .sources import load_sources
from .sources.base import SourceError
from .sources.datagov import DataGovSource

FIELD_VARIANTS = [
    "filters[arrival_date]",
    "filters[arrival_date.keyword]",
    "filters[Arrival_Date]",
    "filters[Arrival_Date.keyword]",
]


def _call(src: DataGovSource, params: dict):
    try:
        return src._get(params)
    except SourceError as exc:
        return {"_error": str(exc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--source", default="datagov_variety")
    args = ap.parse_args(argv)

    src = load_sources(args.config)[args.source]
    state = yaml.safe_load(open(args.scope))["state"]
    today = dt.date.today()

    print("=== A. which date filter is exact? (EXACT = every row is that day AND total is small)")
    for day in (today - dt.timedelta(days=2), today - dt.timedelta(days=21)):
        value = day.strftime("%d/%m/%Y")
        for field in FIELD_VARIANTS:
            p = _call(src, {"limit": 20, "filters[state.keyword]": state, field: value})
            if "_error" in p:
                print(f"{value}  {field:<32} ERROR {p['_error']}")
                continue
            recs = p.get("records") or []
            dates = set(_dates(recs))
            total = p.get("total")
            exact = bool(recs) and dates == {value} and total is not None and int(total) < 50_000
            print(f"{value}  {field:<32} total={total} returned={len(recs)} dates={sorted(dates)[:3]}"
                  f"  -> {'EXACT' if exact else 'no'}")

    print("\n=== B. how deep can we page? (state filter, newest first)")
    for offset in (0, 5_000, 9_990, 10_000, 50_000, 200_000):
        p = _call(src, {"limit": 3, "offset": offset, "filters[state.keyword]": state,
                        "sort[Arrival_Date]": "desc"})
        if "_error" in p:
            print(f"offset={offset:<8} ERROR {p['_error']}")
        else:
            recs = p.get("records") or []
            print(f"offset={offset:<8} returned={len(recs)} dates={_dates(recs)}")

    print("\n=== C. are exact slice filters available? (for fetching in small pieces)")
    tests = [
        {"filters[commodity.keyword]": "Soyabean"},
        {"filters[district.keyword]": "Indore"},
        {"filters[commodity.keyword]": "Soyabean", "filters[district.keyword]": "Indore"},
        {"filters[commodity.keyword]": "Gram"},                      # should NOT match Bengal Gram
        {"filters[market.keyword]": "Indore APMC"},
    ]
    for extra in tests:
        p = _call(src, {"limit": 3, "filters[state.keyword]": state, **extra})
        label = ", ".join(f"{k[8:-1]}={v}" for k, v in extra.items())
        if "_error" in p:
            print(f"{label:<55} ERROR {p['_error']}")
        else:
            recs = p.get("records") or []
            names = sorted({str(r.get("Commodity") or r.get("commodity")) for r in recs})
            print(f"{label:<55} total={p.get('total')} returned={len(recs)} commodities={names}")

    print("\n=== D. how far back does each state go in this API? (oldest record)")
    for st in ("Madhya Pradesh", "Maharashtra", "Rajasthan", "Gujarat", "Karnataka",
               "Uttar Pradesh", "Punjab", "Haryana", "Andhra Pradesh", "Telangana"):
        p = _call(src, {"limit": 1, "filters[state.keyword]": st, "sort[Arrival_Date]": "asc"})
        if "_error" in p:
            print(f"{st:<16} ERROR {p['_error']}")
        else:
            print(f"{st:<16} oldest={_dates(p.get('records') or [])} rows={p.get('total')}")

    print("\n=== E. onion history in Maharashtra (for the 2023-24 export-ban drift demo)")
    p = _call(src, {"limit": 1, "filters[state.keyword]": "Maharashtra",
                    "filters[commodity.keyword]": "Onion", "sort[Arrival_Date]": "asc"})
    print("ERROR " + p["_error"] if "_error" in p else
          f"oldest={_dates(p.get('records') or [])} rows={p.get('total')}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
