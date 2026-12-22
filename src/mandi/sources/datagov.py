"""Adapter for the data.gov.in (OGD) resource API.

Response shape (JSON): {"records": [...], "total": N, "count": n, "limit": L, "offset": O}.
Field names have varied over time (e.g. "Min_x0020_Price" vs "min_price"), so keys are
normalized before mapping.

Verified against the live resource (Dec 2026): ~84M rows from 2001 to today, no arrivals
quantity field. The index holds two generations of rows:
  * rows from 2025-11-01 on:  exact state filter is `filters[state.keyword]`
  * older rows (to 2025-10-31): exact state filter is `filters[State]`; `.keyword` filters match nothing
`filters[Arrival_Date]=DD/MM/YYYY` is an exact-day filter for both generations. The lowercase
`filters[arrival_date]` is a word-piece OR match and must not be used.
With these exact filters `total` matches a full-day census, so it is used to detect pages the
server silently returned empty (which otherwise look like "no data that day").
"""
from __future__ import annotations

import datetime as dt
import os
import re
import sys
import time
from typing import Callable, Iterator

import pandas as pd
import requests

from ..schema import to_canonical
from .base import HealthResult, Source, SourceError

BASE_URL = "https://api.data.gov.in/resource/{resource_id}"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}
NEWEST_FIRST = {"sort[Arrival_Date]": "desc"}
DATE_FILTER = "filters[Arrival_Date]"          # exact day, both generations of rows
STATE_FILTER = "filters[state.keyword]"        # rows from LEGACY_CUTOVER on
STATE_FILTER_LEGACY = "filters[State]"         # rows before LEGACY_CUTOVER
LEGACY_CUTOVER = dt.date(2025, 11, 1)

_RENAME = {
    "min_price": "min_price", "max_price": "max_price", "modal_price": "modal_price",
    "arrival_date": "arrival_date", "state": "state", "district": "district",
    "market": "market", "commodity": "commodity", "variety": "variety", "grade": "grade",
}


def _norm_key(key: str) -> str:
    key = key.replace("_x0020_", "_").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", key).strip("_")


class DataGovSource(Source):
    def __init__(
        self,
        name: str,
        resource_id: str,
        api_key: str | None,
        page_size: int = 1000,
        timeout: float = 90,
        max_retries: int = 3,
        date_filter: str = DATE_FILTER,
        legacy_cutover: dt.date = LEGACY_CUTOVER,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.name = name
        self.resource_id = resource_id
        self.api_key = api_key
        self.page_size = page_size
        self.timeout = timeout
        self.max_retries = max_retries
        self.date_filter = date_filter
        self.legacy_cutover = legacy_cutover
        self.session = session or requests.Session()
        self._sleep = sleep

    @classmethod
    def from_config(cls, name: str, cfg: dict, **kw) -> "DataGovSource":
        return cls(
            name=name,
            resource_id=cfg["resource_id"],
            api_key=os.environ.get(cfg.get("api_key_env", "DATA_GOV_IN_API_KEY")),
            page_size=int(cfg.get("page_size", 1000)),
            date_filter=cfg.get("date_filter", DATE_FILTER),
            **kw,
        )

    # -- HTTP -----------------------------------------------------------------
    def _get(self, params: dict) -> dict:
        if not self.api_key:
            raise SourceError("API key missing (set DATA_GOV_IN_API_KEY)")
        params = {"api-key": self.api_key, "format": "json", **params}
        url = BASE_URL.format(resource_id=self.resource_id)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout, headers=HEADERS)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = exc
            else:
                if resp.status_code in (401, 403):
                    raise SourceError(f"auth rejected (HTTP {resp.status_code}): check API key")
                if resp.status_code == 404:
                    raise SourceError("resource not found (HTTP 404): check resource_id / API availability")
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = SourceError(f"HTTP {resp.status_code}")
                elif resp.status_code >= 400:
                    raise SourceError(f"HTTP {resp.status_code}")
                else:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise SourceError("response was not JSON") from exc
            self._sleep(min(2 ** attempt, 30))
        msg = re.sub(r"api-key=[^&\s]+", "api-key=***", str(last_err))
        raise SourceError(f"gave up after {self.max_retries} attempts: {msg}")

    def _pages(
        self, state: str | None, max_rows: int | None = None, extra: dict | None = None
    ) -> Iterator[list[dict]]:
        offset = 0
        while True:
            limit = self.page_size if max_rows is None else min(self.page_size, max_rows - offset)
            if limit <= 0:
                return
            params: dict = {"limit": limit, "offset": offset, **(extra or {})}
            if state:
                params["filters[state.keyword]"] = state
            payload = self._get(params)
            records = payload.get("records") or []
            if not records:
                return
            yield records
            offset += len(records)
            total = payload.get("total")
            if total is not None and offset >= int(total):
                return

    # -- Source API -------------------------------------------------------------
    @staticmethod
    def _frame(records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        df.columns = [_norm_key(c) for c in df.columns]
        return df.rename(columns=_RENAME)

    def _day_params(self, day: dt.date, state: str | None) -> dict:
        params: dict = {self.date_filter: day.strftime("%d/%m/%Y")}
        if state:
            key = STATE_FILTER_LEGACY if day < self.legacy_cutover else STATE_FILTER
            params[key] = state
        return params

    def count_day(self, day: dt.date, state: str | None = None) -> int | None:
        """Row count the server reports for one day (one cheap request), or None if absent."""
        total = self._get({**self._day_params(day, state), "limit": 1}).get("total")
        return int(total) if total is not None else None

    def fetch_day(
        self, day: dt.date, state: str | None = None, attempts: int = 3
    ) -> Iterator[pd.DataFrame]:
        """All records for one arrival date.

        Nothing is yielded until the whole day is fetched, so a failure never leaves a
        half-day behind. The row count is checked against the server's `total`: a short
        count (the server sometimes returns an empty page with HTTP 200) is retried.
        If the server ignores the date filter we stop instead of paging the whole table.
        """
        base = self._day_params(day, state)
        frames: list[pd.DataFrame] = []
        for attempt in range(1, attempts + 1):
            frames, offset, total = [], 0, None
            while True:
                payload = self._get({**base, "limit": self.page_size, "offset": offset})
                records = payload.get("records") or []
                if total is None and payload.get("total") is not None:
                    total = int(payload["total"])
                if not records:
                    break
                df = to_canonical(self._frame(records), self.name)
                same_day = df[df["arrival_date"] == day]
                if same_day.empty:
                    raise SourceError(
                        f"server ignored the date filter for {day} (returned other dates); stopping"
                    )
                frames.append(same_day)
                offset += len(records)
            if not total or offset >= total:
                break  # complete (or the server says the day is empty)
            if attempt < attempts:
                self._sleep(5 * attempt)
                continue
            if offset == 0:
                raise SourceError(f"server returned no rows for {day} but reports {total}")
            print(f"   WARNING {day}: got {offset} of {total} rows after {attempts} tries",
                  file=sys.stderr, flush=True)
        yield from frames

    def fetch(self, start=None, end=None, state=None) -> Iterator[pd.DataFrame]:
        """Day-by-day fetch from `start` to `end` (default: the last 3 days)."""
        end = end or dt.date.today()
        start = start or end - dt.timedelta(days=2)
        for i in range((end - start).days + 1):
            yield from self.fetch_day(start + dt.timedelta(days=i), state)

    def probe(self) -> HealthResult:
        sorted_ok = True
        try:
            try:
                records = next(self._pages(None, max_rows=5, extra=NEWEST_FIRST), [])
            except SourceError as exc:
                if not str(exc).startswith("HTTP 4"):
                    raise
                sorted_ok = False  # server rejected the sort parameter; retry without it
                records = next(self._pages(None, max_rows=5), [])
        except SourceError as exc:
            return HealthResult(self.name, False, str(exc))
        except Exception as exc:  # never raise from a probe
            return HealthResult(self.name, False, f"unexpected error: {exc!r}")
        if not records:
            return HealthResult(self.name, False, "API reachable but returned no records")
        df = to_canonical(self._frame(records), self.name)
        latest = df["arrival_date"].dropna().max()
        detail = "ok" if sorted_ok else "ok (sort unavailable: latest date is from the first page only)"
        return HealthResult(self.name, True, detail, rows=len(df),
                            latest_date=latest if pd.notna(latest) else None)
