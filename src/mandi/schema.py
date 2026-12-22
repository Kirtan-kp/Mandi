"""Canonical record schema shared by every source adapter."""
from __future__ import annotations

import pandas as pd

CANONICAL = [
    "state", "district", "market", "commodity", "variety", "grade",
    "arrival_date", "min_price", "max_price", "modal_price", "arrivals_qtl",
    "source",
]
NUMERIC = ["min_price", "max_price", "modal_price", "arrivals_qtl"]
# One physical record = one of these keys per day. Used to dedupe on re-ingest.
KEY = ["state", "district", "market", "commodity", "variety", "grade", "arrival_date"]


def parse_dates(col: pd.Series) -> pd.Series:
    """Strict-first date parsing. ISO (YYYY-MM-DD) and DD/MM/YYYY are tried with explicit
    formats; only leftovers fall back to day-first guessing. A blanket dayfirst=True would
    turn ISO 2026-12-11 into 12 Nov, silently landing data on the wrong day."""
    text = col.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        todo = out.isna() & text.notna()
        if not todo.any():
            break
        sample = text[todo].str.slice(0, 10) if fmt == "%Y-%m-%d" else text[todo]
        out[todo] = pd.to_datetime(sample, format=fmt, errors="coerce")
    todo = out.isna() & text.notna()
    if todo.any():
        out[todo] = pd.to_datetime(text[todo], dayfirst=True, errors="coerce", format="mixed")
    return out.dt.date


def to_canonical(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Coerce a source frame to the canonical columns.

    Raw landing stays raw: unparseable numbers/dates become NaN/NaT instead of being
    dropped, so the validation layer (week 2) can count and quarantine them.
    """
    out = df.copy()
    for col in CANONICAL:
        if col not in out.columns:
            out[col] = pd.NA
    out["arrival_date"] = parse_dates(out["arrival_date"])
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["state", "district", "market", "commodity", "variety", "grade"]:
        out[col] = out[col].astype("string").str.strip()
    out["source"] = source
    return out[CANONICAL]
