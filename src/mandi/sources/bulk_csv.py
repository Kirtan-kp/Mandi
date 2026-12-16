"""Adapter for bulk historical CSV exports (read in chunks; files can be large)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd

from ..schema import to_canonical
from .base import HealthResult, Source, SourceError


class BulkCsvSource(Source):
    def __init__(self, name: str, path: str | Path, columns: dict[str, str], chunksize: int = 200_000):
        self.name = name
        self.path = Path(path)
        self.columns = columns
        self.chunksize = chunksize

    @classmethod
    def from_config(cls, name: str, cfg: dict, **kw) -> "BulkCsvSource":
        return cls(name=name, path=cfg["path"], columns=cfg["columns"], **kw)

    def _check(self) -> None:
        if not self.path.exists():
            raise SourceError(f"file not found: {self.path}")

    def _chunks(self) -> Iterator[pd.DataFrame]:
        self._check()
        for chunk in pd.read_csv(self.path, chunksize=self.chunksize, dtype=str):
            missing = [c for c in self.columns if c not in chunk.columns]
            if missing and len(missing) == len(self.columns):
                raise SourceError(f"none of the mapped columns found; file has {list(chunk.columns)[:12]}")
            yield to_canonical(chunk.rename(columns=self.columns), self.name)

    def fetch(self, start=None, end=None, state=None) -> Iterator[pd.DataFrame]:
        for df in self._chunks():
            if state:
                df = df[df["state"].str.casefold() == state.casefold()]
            if start is not None:
                df = df[df["arrival_date"] >= start]
            if end is not None:
                df = df[df["arrival_date"] <= end]
            if len(df):
                yield df

    def probe(self) -> HealthResult:
        try:
            first = next(self._chunks(), None)
        except SourceError as exc:
            return HealthResult(self.name, False, str(exc))
        except Exception as exc:
            return HealthResult(self.name, False, f"unexpected error: {exc!r}")
        if first is None or first.empty:
            return HealthResult(self.name, False, "file is empty")
        latest = first["arrival_date"].dropna().max()
        return HealthResult(self.name, True, "ok (first chunk)", rows=len(first),
                            latest_date=latest if pd.notna(latest) else None)
