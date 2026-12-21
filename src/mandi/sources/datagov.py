"""Adapter for the data.gov.in (OGD) resource API.

Response shape (JSON): {"records": [...], "total": N, "count": n, "limit": L, "offset": O}.
Field names have varied over time (e.g. "Min_x0020_Price" vs "min_price"), so keys are
normalized before mapping. The date filter format is not guaranteed, so dates are
filtered client-side after paging through the state's records.
"""
from __future__ import annotations

import datetime as dt
import os
import re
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
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.name = name
        self.resource_id = resource_id
        self.api_key = api_key
        self.page_size = page_size
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self._sleep = sleep

    @classmethod
    def from_config(cls, name: str, cfg: dict, **kw) -> "DataGovSource":
        return cls(
            name=name,
            resource_id=cfg["resource_id"],
            api_key=os.environ.get(cfg.get("api_key_env", "DATA_GOV_IN_API_KEY")),
            page_size=int(cfg.get("page_size", 1000)),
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

    def _pages(self, state: str | None, max_rows: int | None = None) -> Iterator[list[dict]]:
        offset = 0
        while True:
            limit = self.page_size if max_rows is None else min(self.page_size, max_rows - offset)
            if limit <= 0:
                return
            params: dict = {"limit": limit, "offset": offset}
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

    def fetch(self, start=None, end=None, state=None) -> Iterator[pd.DataFrame]:
        for records in self._pages(state):
            df = to_canonical(self._frame(records), self.name)
            if start is not None:
                df = df[df["arrival_date"] >= start]
            if end is not None:
                df = df[df["arrival_date"] <= end]
            if len(df):
                yield df

    def probe(self) -> HealthResult:
        try:
            records = next(self._pages(None, max_rows=5), [])
        except SourceError as exc:
            return HealthResult(self.name, False, str(exc))
        except Exception as exc:  # never raise from a probe
            return HealthResult(self.name, False, f"unexpected error: {exc!r}")
        if not records:
            return HealthResult(self.name, False, "API reachable but returned no records")
        df = to_canonical(self._frame(records), self.name)
        latest = df["arrival_date"].dropna().max()
        return HealthResult(self.name, True, "ok", rows=len(df), latest_date=latest if pd.notna(latest) else None)
