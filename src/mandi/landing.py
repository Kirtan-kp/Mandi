"""Immutable-ish raw landing zone: one parquet file per (source, arrival date).

Raw means raw: rows are kept exactly as the source sent them. Nothing is dropped because it
"looks like" another row (the source has rows sharing market/commodity/variety/grade/date
with DIFFERENT prices; choosing between them is the cleaning layer's job, with a logged rule).

Two write modes:
  replace=True   the frame is the complete day from the source; the day file is overwritten.
  replace=False  (default) merge into the existing day file, dropping only rows identical in
                 every column, so re-ingesting a chunk twice is harmless.
Point `root` at a mounted or synced S3 path later; the layout is S3-friendly.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from .schema import CANONICAL


def _path(root: Path, source: str, day: dt.date) -> Path:
    return root / f"source={source}" / f"year={day.year}" / f"{day.isoformat()}.parquet"


def has_day(root: str | Path, source: str, day: dt.date) -> bool:
    return _path(Path(root), source, day).exists()


def count_rows(root: str | Path, source: str, day: dt.date) -> int:
    path = _path(Path(root), source, day)
    return len(pd.read_parquet(path, columns=["arrival_date"])) if path.exists() else 0


def write_raw(
    df: pd.DataFrame,
    root: str | Path,
    ingested_at: dt.datetime | None = None,
    replace: bool = False,
) -> int:
    """Write a canonical frame into the landing zone. Returns number of day-files touched."""
    root = Path(root)
    ingested_at = ingested_at or dt.datetime.now(dt.timezone.utc)
    df = df[df["arrival_date"].notna()].copy()
    df["ingested_at"] = ingested_at
    touched = 0
    for (source, day), part in df.groupby(["source", "arrival_date"]):
        path = _path(root, source, day)
        if path.exists() and not replace:
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
            part = part.drop_duplicates(subset=CANONICAL, keep="last")  # identical rows only
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(path, index=False)
        touched += 1
    return touched


def read_raw(root: str | Path, source: str | None = None) -> pd.DataFrame:
    root = Path(root)
    pattern = f"source={source}/**/*.parquet" if source else "source=*/**/*.parquet"
    files = sorted(root.glob(pattern))
    if not files:
        return pd.DataFrame(columns=CANONICAL)
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
