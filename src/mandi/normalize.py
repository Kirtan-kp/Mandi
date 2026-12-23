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


def market_key(value, aliases: dict[str, str] | None = None) -> str | None:
    """Like make_key, but ignores a trailing "APMC". From Nov 2025 the source renamed markets
    (Hubli (Amaragol) -> Hubli (Amaragol) APMC, Kalapipal(F&V) -> Kalapipal(F&V) APMC), which
    otherwise splits every market's history into two short series."""
    key = make_key(value)
    if key is None:
        return None
    key = re.sub(r"\s+apmc$", "", key).strip()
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


def _map_unique(series: pd.Series, fn) -> pd.Series:
    """Apply fn once per distinct value (a few hundred names) instead of once per row (millions)."""
    mapping = {u: fn(u) for u in series.dropna().unique()}
    return series.map(mapping)


def add_keys(df: pd.DataFrame, aliases: dict[str, dict[str, str]]) -> pd.DataFrame:
    out = df.copy()
    out["commodity_key"] = _map_unique(out["commodity"], lambda v: make_key(v, aliases["commodity"]))
    out["market_key"] = _map_unique(out["market"], lambda v: market_key(v, aliases["market"]))
    out["state_key"] = _map_unique(out["state"], make_key)
    return out
