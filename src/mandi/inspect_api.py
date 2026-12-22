"""Look inside the data.gov.in resource: how big it is, what order, how fresh.

    python -m mandi.inspect_api

Makes ~6 small requests (it can take a few minutes if the server is slow).
Never prints your API key.
"""
from __future__ import annotations

import argparse
import datetime as dt

import yaml

from .sources import load_sources
from .sources.base import SourceError
from .sources.datagov import DataGovSource

SHOW = ("state", "district", "market", "commodity", "variety", "arrival_date", "modal_price")


def _pick(rec: dict) -> dict:
    norm = {k.replace("_x0020_", "_").lower(): v for k, v in rec.items()}
    return {k: norm.get(k) for k in SHOW if k in norm}


def _dates(recs: list[dict]) -> list[str]:
    out = []
    for r in recs:
        norm = {k.replace("_x0020_", "_").lower(): v for k, v in r.items()}
        if norm.get("arrival_date"):
            out.append(str(norm["arrival_date"]))
    return out


def _try(label: str, src: DataGovSource, params: dict) -> dict | None:
    print(f"\n--- {label}")
    try:
        payload = src._get(params)
    except SourceError as exc:
        print(f"   FAILED: {exc}")
        return None
    recs = payload.get("records") or []
    print(f"   total={payload.get('total')}  returned={len(recs)}")
    for r in recs:
        print("   ", _pick(r))
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--source", default="datagov_variety")
    args = ap.parse_args(argv)

    src = load_sources(args.config)[args.source]
    if not isinstance(src, DataGovSource):
        raise SystemExit(f"{args.source} is not a data.gov.in source")
    state = yaml.safe_load(open(args.scope))["state"]

    first = _try("1. first 3 records (offset 0)", src, {"limit": 3, "offset": 0})
    if not first:
        return 1
    total = int(first.get("total") or 0)
    print(f"\n   field names: {sorted(first['records'][0].keys()) if first.get('records') else '?'}")

    if total > 3:
        _try(f"2. last 3 records (offset {total - 3})", src, {"limit": 3, "offset": total - 3})

    for key in ("arrival_date", "Arrival_Date"):
        got = _try(f"3. sorted newest first (sort[{key}]=desc)", src,
                   {"limit": 3, "sort[" + key + "]": "desc"})
        if got and got.get("records"):
            print("   dates:", _dates(got["records"]))
            break

    mp = _try(f"4. only {state}", src, {"limit": 3, "filters[state.keyword]": state})
    if mp and mp.get("records"):
        print("   dates:", _dates(mp["records"]))

    yday = (dt.date.today() - dt.timedelta(days=2)).strftime("%d/%m/%Y")
    _try(f"5. {state} on {yday} (date filter)", src,
         {"limit": 3, "filters[state.keyword]": state, "filters[arrival_date]": yday})

    for direction, word in (("asc", "OLDEST"), ("desc", "NEWEST")):
        got = _try(f"6. {state}: {word} record (sort Arrival_Date {direction})", src,
                   {"limit": 1, "filters[state.keyword]": state, "sort[Arrival_Date]": direction})
        if got and got.get("records"):
            print("   dates:", _dates(got["records"]))

    print("\n--- 7. per-commodity history in", state, "(oldest record; 'total' may be unreliable)")
    for name in ("Soyabean", "Wheat", "Gram", "Onion", "Tomato", "Potato"):
        _try(f"   commodity={name}", src,
             {"limit": 1, "filters[state.keyword]": state, "filters[commodity]": name,
              "sort[Arrival_Date]": "asc"})

    print("\nDone. Paste everything above (it contains no key).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
