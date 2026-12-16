"""Name normalization. Mandi/commodity spellings vary across sources and years."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml


def clean(value) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return re.sub(r"\s+", " ", str(value)).strip()


def make_key(value, aliases: dict[str, str] | None = None) -> str | None:
    text = clean(value)
    if text is None:
        return None
    key = re.sub(r"[^\w\s]", "", text.casefold())
    key = re.sub(r"\s+", " ", key).strip()
    return (aliases or {}).get(key, key)


def load_aliases(path: str | Path = "config/aliases.yaml") -> dict[str, dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return {"commodity": {}, "market": {}}
    data = yaml.safe_load(p.read_text()) or {}
    return {
        "commodity": {str(k): str(v) for k, v in (data.get("commodity") or {}).items()},
        "market": {str(k): str(v) for k, v in (data.get("market") or {}).items()},
    }


def add_keys(df: pd.DataFrame, aliases: dict[str, dict[str, str]]) -> pd.DataFrame:
    out = df.copy()
    out["commodity_key"] = out["commodity"].map(lambda v: make_key(v, aliases["commodity"]))
    out["market_key"] = out["market"].map(lambda v: make_key(v, aliases["market"]))
    out["state_key"] = out["state"].map(make_key)
    return out
