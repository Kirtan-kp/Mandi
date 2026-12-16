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


def to_canonical(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Coerce a source frame to the canonical columns.

    Raw landing stays raw: unparseable numbers/dates become NaN/NaT instead of being
    dropped, so the validation layer (week 2) can count and quarantine them.
    """
    out = df.copy()
    for col in CANONICAL:
        if col not in out.columns:
            out[col] = pd.NA
    out["arrival_date"] = pd.to_datetime(out["arrival_date"], dayfirst=True, errors="coerce").dt.date
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["state", "district", "market", "commodity", "variety", "grade"]:
        out[col] = out[col].astype("string").str.strip()
    out["source"] = source
    return out[CANONICAL]
