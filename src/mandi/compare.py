"""Score the aggregation strategies by how noisy each crop's daily series becomes.

    python -m mandi.compare

Noise = |change in log price| between consecutive reported days (gap <= 3 days). Real markets
move a few percent a day; a series that flips between a premium and a cheap grade shows big
jumps that are not market moves. Lower is better, but only if `days` (history kept) stays close
to median_all, because a strategy can look calm simply by throwing days away.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import yaml

from .clean import STRATEGIES, aggregate_days, load_selection, prepare, select_rows
from .landing import read_raw
from .normalize import load_aliases


def daily_noise(daily: pd.DataFrame, max_gap_days: int = 3) -> pd.Series:
    d = daily.sort_values(["commodity_key", "market_key", "date"])
    g = d.groupby(["commodity_key", "market_key"])
    step = np.log(d["modal_price"]).groupby([d["commodity_key"], d["market_key"]]).diff().abs()
    gap = g["date"].diff().dt.days
    return step[gap.le(max_gap_days)].dropna()


def noise_table(valid: pd.DataFrame, strategies=STRATEGIES) -> pd.DataFrame:
    rows = []
    for strat in strategies:
        daily = aggregate_days(select_rows(valid, strat))
        step = daily_noise(daily)
        for crop, sub in daily.groupby("commodity_key"):
            s = step[step.index.isin(sub.index)]
            rows.append({
                "crop": crop, "strategy": strat, "days": len(sub),
                "noise_p50": float(s.median()) if len(s) else np.nan,
                "noise_p90": float(s.quantile(0.9)) if len(s) else np.nan,
            })
    out = pd.DataFrame(rows)
    base = out[out["strategy"] == "median_all"].set_index("crop")["days"]
    out["days_vs_median_all"] = out["days"] / out["crop"].map(base)
    return out.sort_values(["crop", "noise_p90"]).reset_index(drop=True)


def show(table: pd.DataFrame, out=print) -> None:
    out(f"{'crop':<9}{'strategy':<18}{'days':>7}{'kept':>7}{'noise p50':>11}{'noise p90':>11}")
    for crop, sub in table.groupby("crop", sort=True):
        for _, r in sub.iterrows():
            out(f"{crop:<9}{r['strategy']:<18}{int(r['days']):>7}{r['days_vs_median_all']:>7.0%}"
                f"{r['noise_p50']:>10.1%}{r['noise_p90']:>11.1%}")
        out("")
    out("Pick per crop the lowest noise that still keeps most days (kept >= ~85%).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--selection", default="config/selected_series.yaml")
    ap.add_argument("--scope", default="config/scope.yaml")
    ap.add_argument("--aliases", default="config/aliases.yaml")
    ap.add_argument("--jump-ratio", type=float, default=8.0)
    ap.add_argument("--modal-tol", type=float, default=0.10)
    args = ap.parse_args(argv)
    raw = read_raw(args.raw_root)
    if raw.empty:
        print("no raw data; run mandi.backfill first")
        return 1
    scope = yaml.safe_load(open(args.scope))
    _, _, valid, _ = prepare(raw, load_selection(args.selection), load_aliases(args.aliases),
                             scope["state"], args.jump_ratio, args.modal_tol)
    show(noise_table(valid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
