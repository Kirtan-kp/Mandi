import pandas as pd
import pytest

from mandi.clean import clean, load_selection
from mandi.schema import to_canonical

ALIASES = {"commodity": {}, "market": {}}
SEL = {"wheat": ["indore"]}
BASE = dict(state="Madhya Pradesh", district="Indore", market="Indore", commodity="Wheat",
            variety="x", grade="FAQ", min_price=2000, max_price=2600, modal_price=2400,
            arrival_date="2026-12-01")


def _raw(rows):
    return to_canonical(pd.DataFrame([{**BASE, **r} for r in rows]), "src")


def _run(rows, **kw):
    return clean(_raw(rows), SEL, ALIASES, "Madhya Pradesh", **kw)


def _normal_history(n=10, price=2400):
    return [{"arrival_date": f"2026-11-{d:02d}", "modal_price": price} for d in range(1, n + 1)]


def test_each_rule_quarantines_with_its_own_reason():
    rows = [
        {},                                                     # fine
        {"min_price": -5, "arrival_date": "2026-12-02"},        # non-positive
        {"min_price": 3000, "max_price": 2000, "modal_price": 2500, "arrival_date": "2026-12-03"},
        {"modal_price": 9000, "arrival_date": "2026-12-04"},    # above max
        {"modal_price": None, "arrival_date": "2026-12-05"},    # missing modal
        {"arrival_date": "not a date"},                         # bad date
    ]
    daily, quarantine, report = _run(rows)
    got = sorted(quarantine["reason"])
    assert got == sorted(["non_positive_price", "min_gt_max", "modal_out_of_range",
                          "missing_price", "bad_date"])
    assert len(daily) == 1 and report["rows_quarantined"] == 5


def test_unit_jump_is_caught_but_a_real_shock_is_not():
    rows = _normal_history() + [
        {"arrival_date": "2026-12-01", "min_price": 230000, "max_price": 250000, "modal_price": 240000},  # x100
        {"arrival_date": "2026-12-02", "min_price": 8000, "max_price": 9500, "modal_price": 9000},        # x3.75
    ]
    daily, quarantine, _ = _run(rows)
    assert quarantine["reason"].tolist() == ["price_unit_jump"]
    assert quarantine["modal_price"].iat[0] == 240000
    assert 9000 in daily["modal_price"].tolist()        # genuine spike survives


def test_small_series_skip_the_jump_check():
    rows = [{"arrival_date": "2026-12-01"}, {"arrival_date": "2026-12-02", "min_price": 230000,
            "max_price": 250000, "modal_price": 240000}]
    _, quarantine, _ = _run(rows)
    assert quarantine.empty                              # 2 rows: no reliable median


def test_conflicting_entries_for_one_day_use_the_median_and_are_counted():
    rows = [{"modal_price": 2230, "min_price": 1755, "max_price": 2310},
            {"modal_price": 2225, "min_price": 1780, "max_price": 2310},
            {"modal_price": 2500, "min_price": 1790, "max_price": 2600}]
    daily, quarantine, report = _run(rows)
    row = daily.iloc[0]
    assert len(daily) == 1 and quarantine.empty
    assert row["modal_price"] == 2230 and row["n_rows"] == 3 and row["n_distinct_modal"] == 3
    assert row["modal_low"] == 2225 and row["modal_high"] == 2500
    assert report["price_conflict_days"] == 1 and report["rows_collapsed_into_days"] == 2


def test_exact_repeats_are_not_conflicts():
    daily, _, report = _run([{}, {}])
    assert daily["n_rows"].iat[0] == 2 and daily["n_distinct_modal"].iat[0] == 1
    assert report["price_conflict_days"] == 0


def test_scope_state_and_apmc_rename_are_handled():
    rows = [
        {"market": "Indore", "arrival_date": "2025-10-31"},
        {"market": "Indore APMC", "arrival_date": "2025-11-01"},     # renamed market, same series
        {"market": "Ujjain"},                                        # not selected
        {"state": "Gujarat"},                                        # other state
        {"commodity": "Soyabean"},                                   # not selected crop
    ]
    daily, quarantine, report = _run(rows)
    assert sorted(daily["date"].dt.strftime("%Y-%m-%d")) == ["2025-10-31", "2025-11-01"]
    assert daily["market_key"].nunique() == 1
    assert report["rows_in_scope"] == 2 and report["rows_in_state"] == 4 and report["rows_out_of_scope"] == 2


def test_accounting_adds_up():
    rows = _normal_history() + [{"modal_price": None, "arrival_date": "2026-12-09"},
                                {"modal_price": 2400, "arrival_date": "2026-11-01"}]   # a repeat day
    daily, quarantine, r = _run(rows)
    assert r["rows_in_scope"] == r["rows_quarantined"] + r["rows_valid"]
    assert r["rows_valid"] == r["daily_rows"] + r["rows_collapsed_into_days"]
    assert len(daily) == r["daily_rows"] and len(quarantine) == r["rows_quarantined"]


def test_output_dates_are_real_datetimes_and_sorted():
    daily, _, _ = _run([{"arrival_date": "2026-12-03"}, {"arrival_date": "2026-12-01"}])
    assert str(daily["date"].dtype).startswith("datetime64")
    assert daily["date"].is_monotonic_increasing


def test_load_selection(tmp_path):
    p = tmp_path / "sel.yaml"
    p.write_text("series:\n  wheat:\n  - {market: indore, district: Indore, coverage: 0.9}\n"
                 "  gram:\n  - {market: damoh, district: Damoh, coverage: 0.7}\n")
    assert load_selection(p) == {"wheat": ["indore"], "gram": ["damoh"]}
