"""Flag (not delete) daily prices that look wrong in the context of their own series.

Row-level validation cannot see a single-entry day whose "modal" is really the bottom or top of
a wide range. Two checks run on the daily series:

  local_outlier  modal price outside [lo, hi] x the centred rolling median of its own series.
                 A sustained shock moves the median with it, so real spikes are not flagged.
  edge_modal     modal sits at the edge of a range at least `edge_width` times wide AND the
                 price is outside 0.67x-1.5x of the local median.

Days stay in daily_prices.parquet with `ratio_local` and `suspect_reason` ('' = fine), so the
model can train with or without them and metrics can be reported both ways.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def flag_suspect(daily: pd.DataFrame, lo: float = 0.4, hi: float = 2.5, window: int = 15,
                 min_periods: int = 5, edge_width: float = 3.0, edge_band=(0.67, 1.5)) -> pd.DataFrame:
    d = daily.sort_values(["commodity_key", "market_key", "date"]).copy()
    med = d.groupby(["commodity_key", "market_key"])["modal_price"].transform(
        lambda s: s.rolling(window, center=True, min_periods=min_periods).median())
    ratio = d["modal_price"] / med
    outside_band = (ratio < edge_band[0]) | (ratio > edge_band[1])
    width_ok = d["min_price"].notna() & d["max_price"].notna() & (d["max_price"] >= edge_width * d["min_price"])
    at_edge = (d["modal_price"] <= d["min_price"] * 1.02) | (d["modal_price"] >= d["max_price"] * 0.98)
    reason = pd.Series("", index=d.index, dtype=object)
    reason[width_ok & at_edge & outside_band] = "edge_modal"
    reason[(ratio < lo) | (ratio > hi)] = "local_outlier"
    d["ratio_local"] = ratio.round(4)
    d["suspect_reason"] = reason
    return d.reset_index(drop=True)
