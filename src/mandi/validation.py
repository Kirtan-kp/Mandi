"""Row-level validation rules. A row that breaks a rule gets a reason code and goes to quarantine.

Rules are applied in this order and the FIRST one that fires is the reason, so the counts add up:

  bad_date             arrival date missing or unparseable
  missing_price        modal price missing
  non_positive_price   any price <= 0
  min_gt_max           min price above max price
  modal_out_of_range   modal price more than `tol` (default 10%) outside [min, max]
  price_unit_jump      modal price is `jump_ratio` times above/below its own series median
                       (the x10 / x100 / lakh-vs-quintal entry errors)

Real price shocks (an onion spike of 3-5x) stay below the default jump ratio of 8 on purpose.
"""
from __future__ import annotations

import pandas as pd

PRICE_COLS = ["min_price", "max_price", "modal_price"]
REASONS = [
    "bad_date", "missing_price", "non_positive_price", "min_gt_max",
    "modal_out_of_range", "price_unit_jump",
]


def basic_reasons(df: pd.DataFrame, tol: float = 0.10) -> pd.Series:
    """Reason code per row from the rules that need no context ('' = row is fine)."""
    reason = pd.Series("", index=df.index, dtype=object)

    def mark(mask: pd.Series, name: str) -> None:
        reason.loc[(reason == "") & mask] = name

    mark(df["arrival_date"].isna(), "bad_date")
    mark(df["modal_price"].isna(), "missing_price")
    mark((df[PRICE_COLS] <= 0).any(axis=1), "non_positive_price")
    both = df["min_price"].notna() & df["max_price"].notna()
    mark(both & (df["min_price"] > df["max_price"]), "min_gt_max")
    below = df["min_price"].notna() & (df["modal_price"] < df["min_price"] * (1 - tol))
    above = df["max_price"].notna() & (df["modal_price"] > df["max_price"] * (1 + tol))
    mark(below | above, "modal_out_of_range")
    return reason


def unit_jump_mask(df: pd.DataFrame, jump_ratio: float = 8.0, min_rows: int = 5) -> pd.Series:
    """True where modal price is wildly off its own (market, commodity) median.

    Expects rows that already passed `basic_reasons`. Series with fewer than `min_rows`
    rows are skipped: there is no reliable median to compare against.
    """
    grp = df.groupby(["market_key", "commodity_key"])["modal_price"]
    ratio = df["modal_price"] / grp.transform("median")
    enough = grp.transform("size") >= min_rows
    return enough & ((ratio > jump_ratio) | (ratio < 1.0 / jump_ratio))
