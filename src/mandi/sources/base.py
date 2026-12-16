"""Source adapter interface."""
from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

import pandas as pd


class SourceError(RuntimeError):
    """Raised for non-retryable source failures (bad key, missing resource, bad file)."""


@dataclass
class HealthResult:
    source: str
    ok: bool
    detail: str
    rows: int = 0
    latest_date: dt.date | None = None

    @property
    def stale_days(self) -> int | None:
        return None if self.latest_date is None else (dt.date.today() - self.latest_date).days


class Source(ABC):
    name: str

    @abstractmethod
    def fetch(
        self,
        start: dt.date | None = None,
        end: dt.date | None = None,
        state: str | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yield canonical frames (see schema.to_canonical) for the date range."""

    @abstractmethod
    def probe(self) -> HealthResult:
        """Cheap go/no-go check. Must never raise: return ok=False with a reason."""
