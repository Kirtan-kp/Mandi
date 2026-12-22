"""How can we fetch ONE state's pre-Nov-2025 rows? Tests state-filter spellings on old days,
then counts one full all-India day by state (also measures speed).

    python -m mandi.probe_history

Roughly 40-70 small requests. Never prints your key. Paste the whole output back.
"""
from __future__ import annotations

import argparse
import collections
import time

import yaml

from .sources import load_sources
from .sources.base import SourceError

DAYS = ["31/10/2025", "15/03/2024"]
STATE_FILTERS = ["filters[state]", "filters[State]", "filters[state.keyword]", "filters[State.keyword]"]


def _field(rec: dict, name: str):
    for k, v in rec.items():
        if k.replace("_x0020_", "_").lower() == name:
            return v
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--source", default="datagov_variety")
    args = ap.parse_args(argv)
    src = load_sources(args.config)[args.source]
    state = yaml.safe_load(open(args.scope))["state"]

    for day in DAYS:
        print(f"\n=== {day}: state-filter spellings with the exact-day filter (first 200 rows)")
        for key in STATE_FILTERS:
            try:
                p = src._get({"limit": 200, "filters[Arrival_Date]": day, key: state})
            except SourceError as exc:
                print(f"{key:<26} ERROR {exc}")
                continue
            recs = p.get("records") or []
            states = collections.Counter(str(_field(r, "state")) for r in recs)
            print(f"{key:<26} total={p.get('total')} returned={len(recs)} "
                  f"exact_state={states.get(state, 0)} states_seen={dict(states.most_common(5))}")

        print(f"\n=== {day}: full all-India day, counted by state (up to 40 pages of 1000)")
        counts: collections.Counter = collections.Counter()
        t0, pages, offset = time.perf_counter(), 0, 0
        try:
            while pages < 40:
                p = src._get({"limit": 1000, "offset": offset, "filters[Arrival_Date]": day})
                recs = p.get("records") or []
                if not recs:
                    break
                counts.update(str(_field(r, "state")) for r in recs)
                offset += len(recs)
                pages += 1
        except SourceError as exc:
            print(f"   stopped after {pages} pages: {exc}")
        secs = time.perf_counter() - t0
        print(f"   pages={pages} rows={sum(counts.values())} seconds={secs:.0f} "
              f"({secs / max(pages, 1):.1f}s per page)")
        print(f"   {state}: {counts.get(state, 0)} rows; names like it: "
              f"{[k for k in counts if state.split()[0].lower() in k.lower()]}")
        print(f"   top states: {dict(counts.most_common(8))}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
