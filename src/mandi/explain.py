"""Look inside the cleaning results: why rows were quarantined and what the conflicts look like.

    python -m mandi.explain

Reads data/clean/daily_prices.parquet and data/quarantine/quarantine.parquet (run mandi.clean
first). Use it to decide whether the validation thresholds and the median rule are sensible.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

KEYS = ["commodity_key", "market_key"]


def _q(s: pd.Series, qs=(50, 90, 99)) -> dict:
    if s.empty:
        return {f"p{q}": None for q in qs}
    return {f"p{q}": round(float(s.quantile(q / 100)), 4) for q in qs}


def explain(daily: pd.DataFrame, quarantine: pd.DataFrame) -> dict:
    stats: dict = {}

    # --- quarantine by reason x crop
    stats["reason_by_commodity"] = pd.crosstab(quarantine["commodity_key"], quarantine["reason"])

    # --- modal outside [min, max]: how far outside, and on which side?
    m = quarantine[quarantine["reason"] == "modal_out_of_range"]
    above = m["modal_price"] > m["max_price"]
    dev = pd.Series(np.where(above, m["modal_price"] / m["max_price"] - 1,
                             m["min_price"] / m["modal_price"] - 1), index=m.index)
    stats["out_of_range"] = {
        "rows": int(len(m)),
        "above_max_share": round(float(above.mean()), 3) if len(m) else None,
        "deviation": _q(dev),                       # 0.05 = 5% outside the range
        "share_within_10pct": round(float((dev <= 0.10).mean()), 3) if len(m) else None,
        "share_within_25pct": round(float((dev <= 0.25).mean()), 3) if len(m) else None,
        "examples": m.assign(deviation=dev.round(3)).sort_values("deviation", ascending=False)
                     [["commodity_key", "market_key", "arrival_date", "min_price", "max_price",
                       "modal_price", "deviation"]].head(6),
    }

    # --- unit jumps: ratio to the series' own median price
    j = quarantine[quarantine["reason"] == "price_unit_jump"]
    med = daily.groupby(KEYS)["modal_price"].median().rename("series_median").reset_index()
    j = j.merge(med, on=KEYS, how="left")
    j["ratio"] = j["modal_price"] / j["series_median"]
    stats["jumps"] = {
        "rows": int(len(j)),
        "high_share": round(float((j["ratio"] > 1).mean()), 3) if len(j) else None,
        "ratio_when_high": _q(j.loc[j["ratio"] > 1, "ratio"]),
        "ratio_when_low": _q(j.loc[j["ratio"] <= 1, "ratio"]),
        "examples": j.sort_values("ratio", key=lambda s: np.abs(np.log(s)), ascending=False)
                     [["commodity_key", "market_key", "arrival_date", "modal_price",
                       "series_median", "ratio"]].head(6).round(2),
    }

    # --- days that exist only in quarantine: the real cost of rejecting rows
    qd = quarantine.assign(date=pd.to_datetime(quarantine["arrival_date"]))[KEYS + ["date"]].drop_duplicates()
    merged = qd.merge(daily[KEYS + ["date"]], on=KEYS + ["date"], how="left", indicator=True)
    stats["days_lost_entirely"] = int((merged["_merge"] == "left_only").sum())
    stats["daily_rows"] = int(len(daily))

    # --- conflicts: how big, which crops, is it different varieties?
    conflict = daily[daily["n_distinct_modal"] > 1].copy()
    conflict["rel_spread"] = conflict["modal_high"] / conflict["modal_low"] - 1
    share = (conflict.groupby("commodity_key").size() / daily.groupby("commodity_key").size()).fillna(0)
    per_crop = {c: {"conflict_share": round(float(share.get(c, 0)), 3),
                    **{f"spread_{k}": v for k, v in _q(g["rel_spread"]).items()}}
                for c, g in conflict.groupby("commodity_key")}
    stats["conflicts"] = {
        "days": int(len(conflict)),
        "share": round(len(conflict) / len(daily), 3) if len(daily) else None,
        "spread_overall": _q(conflict["rel_spread"]),
        "share_spread_over_10pct": round(float((conflict["rel_spread"] > 0.10).mean()), 3) if len(conflict) else None,
        "by_commodity": per_crop,
    }
    if "n_varieties" in daily.columns and len(conflict):
        multi = conflict["n_varieties"] > 1
        stats["conflicts"]["share_with_several_varieties"] = round(float(multi.mean()), 3)
        stats["conflicts"]["spread_p90_several_varieties"] = _q(conflict.loc[multi, "rel_spread"], (90,))["p90"]
        stats["conflicts"]["spread_p90_single_variety"] = _q(conflict.loc[~multi, "rel_spread"], (90,))["p90"]
    series_share = (conflict.groupby(KEYS).size() / daily.groupby(KEYS).size()).dropna()
    stats["conflicts"]["worst_series"] = series_share.sort_values(ascending=False).head(6).round(3)
    return stats


def show(stats: dict, out: Callable[[str], None] = print) -> None:
    out("=== quarantined rows by reason and crop")
    out(stats["reason_by_commodity"].to_string())
    o = stats["out_of_range"]
    out(f"\n=== modal outside [min, max]: {o['rows']} rows")
    out(f"  above max: {o['above_max_share']}   (rest are below min)")
    out(f"  how far outside (0.05 = 5%): {o['deviation']}")
    out(f"  within 10%: {o['share_within_10pct']}   within 25%: {o['share_within_25pct']}")
    out("  largest deviations:\n" + o["examples"].to_string(index=False))
    j = stats["jumps"]
    out(f"\n=== price_unit_jump: {j['rows']} rows, {j['high_share']} too high (rest too low)")
    out(f"  ratio to series median when high: {j['ratio_when_high']}")
    out(f"  ratio to series median when low:  {j['ratio_when_low']}")
    out("  most extreme:\n" + j["examples"].to_string(index=False))
    out(f"\n=== days that exist ONLY in quarantine (data actually lost): {stats['days_lost_entirely']} "
        f"of {stats['daily_rows']} daily rows")
    c = stats["conflicts"]
    out(f"\n=== conflicting prices: {c['days']} days ({c['share']}); spread = high/low - 1")
    out(f"  spread on conflict days: {c['spread_overall']}   over 10%: {c['share_spread_over_10pct']}")
    if "share_with_several_varieties" in c:
        out(f"  conflict days with several varieties: {c['share_with_several_varieties']}; "
            f"p90 spread then {c['spread_p90_several_varieties']} vs single variety {c['spread_p90_single_variety']}")
    for crop, d in c["by_commodity"].items():
        out(f"  {crop:<8} {d}")
    out("  worst series (share of days with conflicts):\n" + c["worst_series"].to_string())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args(argv)
    root = Path(args.data_dir)
    try:
        daily = pd.read_parquet(root / "clean" / "daily_prices.parquet")
        quarantine = pd.read_parquet(root / "quarantine" / "quarantine.parquet")
    except FileNotFoundError:
        print("run `python -m mandi.clean` first")
        return 1
    show(explain(daily, quarantine))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
