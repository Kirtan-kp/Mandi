"""Go/no-go check for every configured source.

    python -m mandi.health

Exit code 0 if at least one source is healthy, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys

from .sources import load_sources


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/sources.yaml")
    args = ap.parse_args(argv)

    results = [src.probe() for src in load_sources(args.config).values()]
    width = max(len(r.source) for r in results)
    for r in results:
        status = "OK  " if r.ok else "FAIL"
        extra = ""
        if r.ok and r.latest_date is not None:
            extra = f" newest date in first page={r.latest_date} (not necessarily the latest data)"
        print(f"[{status}] {r.source:<{width}}  {r.detail}{extra}")
    healthy = [r for r in results if r.ok]
    print(f"\n{len(healthy)}/{len(results)} sources healthy")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
