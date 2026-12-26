"""Optional Prefect wrapper: schedules and retries the daily refresh, and shows runs in the Prefect UI.

    pip install prefect                 # optional; the pipeline itself does not need it
    python -m mandi.flow                # run once now
    python -m mandi.flow --serve        # keep running and trigger every day at 19:30 IST
    prefect server start                # UI at http://127.0.0.1:4200 (separate terminal)

The flow fails (so Prefect shows it red) when the pipeline reports status "failed".
"""
from __future__ import annotations

import argparse

from prefect import flow, get_run_logger, task

from .pipeline import run_from_config


@task(name="refresh", retries=1, retry_delay_seconds=300)
def refresh(config: str, sources: str) -> dict:
    report = run_from_config(config, sources)
    if report["status"] == "failed":
        bad = next(s for s in report["steps"] if s["status"] == "failed")
        raise RuntimeError(f"pipeline failed at {bad['step']}: {bad['detail']}")
    return report


@flow(name="mandi-daily-refresh")
def daily_refresh(config: str = "config/pipeline.yaml", sources: str = "config/sources.yaml") -> str:
    report = refresh(config, sources)
    get_run_logger().info("pipeline %s in %ss", report["status"], report["seconds"])
    return report["status"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="schedule daily at 19:30 Asia/Kolkata")
    ap.add_argument("--cron", default="30 19 * * *")
    args = ap.parse_args(argv)
    if args.serve:
        from prefect.schedules import Cron
        daily_refresh.serve(name="mandi-daily", schedule=Cron(args.cron, timezone="Asia/Kolkata"))
    else:
        print(daily_refresh())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
