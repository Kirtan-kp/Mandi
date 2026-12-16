"""Build source objects from config/sources.yaml."""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

import yaml

from .base import Source
from .bulk_csv import BulkCsvSource
from .datagov import DataGovSource

_TYPES = {"datagov": DataGovSource, "bulk_csv": BulkCsvSource}

load_dotenv()  # reads .env from the current folder

def load_sources(path: str | Path = "config/sources.yaml") -> dict[str, Source]:
    cfg = yaml.safe_load(Path(path).read_text())["sources"]
    out: dict[str, Source] = {}
    for name, spec in cfg.items():
        kind = spec["type"]
        if kind not in _TYPES:
            raise ValueError(f"unknown source type {kind!r} for {name}")
        out[name] = _TYPES[kind].from_config(name, spec)
    return out
