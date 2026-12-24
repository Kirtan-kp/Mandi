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


def test_modal_tolerance_is_adjustable():
    row = [{"modal_price": 2700}]                    # 3.8% above the max of 2600
    _, strict, _ = _run(row, modal_tol=0.01)
    daily, loose, _ = _run(row)                      # default 10%
    assert strict["reason"].tolist() == ["modal_out_of_range"]
    assert loose.empty and len(daily) == 1


def test_daily_rows_count_varieties():
    daily, _, _ = _run([{"variety": "Lokwan"}, {"variety": "Sharbati", "modal_price": 3100,
                                                 "max_price": 3200}])
    assert daily["n_varieties"].iat[0] == 2 and daily["n_distinct_modal"].iat[0] == 2


def test_explain_reports_deviation_lost_days_and_conflict_causes():
    from mandi.explain import explain
    rows = (_normal_history() + [
        {"arrival_date": "2026-12-01", "modal_price": 2860},                       # 10% above max 2600
        {"arrival_date": "2026-12-02", "min_price": 230000, "max_price": 250000, "modal_price": 240000},
        {"arrival_date": "2026-11-01", "modal_price": 3000, "max_price": 3100, "variety": "other"},  # conflict
    ])
    daily, quarantine, _ = _run(rows, modal_tol=0.01)
    s = explain(daily, quarantine)
    assert s["out_of_range"]["rows"] == 1 and s["out_of_range"]["deviation"]["p50"] == 0.1
    assert s["jumps"]["rows"] == 1 and s["jumps"]["high_share"] == 1.0
    assert s["days_lost_entirely"] == 2                      # both quarantined days have no valid row
    assert s["conflicts"]["days"] == 1 and s["conflicts"]["share_with_several_varieties"] == 1.0


def test_explain_handles_nothing_quarantined():
    from mandi.explain import explain, show
    daily, quarantine, _ = _run([{}])
    lines = []
    show(explain(daily, quarantine), out=lines.append)
    assert any("conflicting prices" in line for line in lines)


def test_load_selection(tmp_path):
    p = tmp_path / "sel.yaml"
    p.write_text("series:\n  wheat:\n  - {market: indore, district: Indore, coverage: 0.9}\n"
                 "  gram:\n  - {market: damoh, district: Damoh, coverage: 0.7}\n")
    assert load_selection(p) == {"wheat": ["indore"], "gram": ["damoh"]}


def test_default_tolerance_is_ten_percent():
    _, q, _ = _run([{"modal_price": 2800}])          # 7.7% above max
    assert q.empty
    _, q, _ = _run([{"modal_price": 3200}])          # 23% above max
    assert q["reason"].tolist() == ["modal_out_of_range"]


GRADED = [
    {"grade": "FAQ", "modal_price": 2400},
    {"grade": "Medium", "modal_price": 1800, "min_price": 1500, "max_price": 2000},
    {"grade": "Non-FAQ", "modal_price": 1700, "min_price": 1500, "max_price": 2000},
]


def test_faq_first_uses_only_faq_when_present():
    daily, _, r = _run(GRADED, aggregate="faq_first")
    assert daily["modal_price"].iat[0] == 2400 and daily["n_rows"].iat[0] == 1
    assert r["rows_not_used"] == 2 and r["aggregate"] == "faq_first"
    assert r["rows_valid"] == r["daily_rows"] + r["rows_collapsed_into_days"] + r["rows_not_used"]


def test_faq_first_keeps_days_that_have_no_faq():
    rows = GRADED + [{"arrival_date": "2026-12-02", "grade": "Medium", "modal_price": 1900,
                      "min_price": 1500, "max_price": 2000}]
    daily, _, _ = _run(rows, aggregate="faq_first")
    assert len(daily) == 2


def test_dominant_variety_keeps_the_most_reported_variety():
    rows = [{"variety": "Lokwan", "arrival_date": f"2026-12-0{d}"} for d in (1, 2, 3)] + [
        {"variety": "Sharbati", "arrival_date": "2026-12-01", "modal_price": 3100, "max_price": 3200}]
    daily, _, r = _run(rows, aggregate="dominant_variety")
    assert len(daily) == 3 and (daily["modal_price"] == 2400).all() and r["rows_not_used"] == 1


def test_dominant_uses_variety_and_grade():
    rows = [{"grade": "FAQ", "arrival_date": f"2026-12-0{d}"} for d in (1, 2)] + [
        {"grade": "Medium", "arrival_date": "2026-12-01", "modal_price": 1800, "min_price": 1500}]
    daily, _, _ = _run(rows, aggregate="dominant")
    assert (daily["modal_price"] == 2400).all() and daily["n_rows"].tolist() == [1, 1]


def test_unknown_aggregate_is_rejected():
    with pytest.raises(ValueError):
        _run([{}], aggregate="mean")


def test_compare_noise_table_prefers_the_steady_strategy():
    from mandi.clean import prepare
    from mandi.compare import noise_table, show
    rows = []
    for d in range(1, 21):                                   # FAQ steady, Medium wobbles
        day = f"2026-12-{d:02d}"
        rows.append({"arrival_date": day, "grade": "FAQ", "modal_price": 2400})
        if d % 2:
            rows.append({"arrival_date": day, "grade": "Medium", "modal_price": 1500,
                         "min_price": 1400, "max_price": 1600})
    _, _, valid, _ = prepare(_raw(rows), SEL, ALIASES, "Madhya Pradesh")
    t = noise_table(valid)
    best = t.sort_values("noise_p90").iloc[0]
    assert best["strategy"] == "faq_first" and best["days_vs_median_all"] == 1.0
    lines = []
    show(t, out=lines.append)
    assert any("faq_first" in line for line in lines)


def test_noise_diagnostic_flags_a_unit_mixup():
    from mandi.noise import add_ratio, summarize
    rows = [{"arrival_date": f"2026-12-{d:02d}", "modal_price": 2400} for d in range(1, 21)]
    rows[9].update(modal_price=1200, min_price=1100, max_price=1300)     # a half-price day
    daily, _, _ = _run(rows)
    d = add_ratio(daily)
    s = summarize(d)
    assert s["off_share"] > 0 and s["worst"]["ratio"].iat[0] == 0.5


def test_suspect_flags_a_lone_edge_day_but_not_a_sustained_shock():
    rows = [{"arrival_date": f"2026-11-{d:02d}", "modal_price": 2400} for d in range(1, 21)]
    rows += [{"arrival_date": f"2026-12-{d:02d}", "modal_price": 6000, "min_price": 5500,
              "max_price": 6500} for d in range(1, 21)]                     # shock, lasts weeks
    rows[3].update(modal_price=1000, min_price=1000, max_price=3500)        # lone edge day, 0.42x
    rows[9].update(modal_price=700, min_price=700, max_price=2600)          # 0.29x -> outlier
    daily, _, r = _run(rows, modal_tol=0.5)
    flagged = daily[daily["suspect_reason"] != ""]
    assert set(flagged["date"].dt.strftime("%Y-%m-%d")) == {"2026-11-04", "2026-11-10"}
    assert flagged.set_index(flagged["date"].dt.strftime("%Y-%m-%d"))["suspect_reason"].to_dict() == {
        "2026-11-04": "edge_modal", "2026-11-10": "local_outlier"}
    assert r["suspect_days"] == 2 and len(daily) == 40
