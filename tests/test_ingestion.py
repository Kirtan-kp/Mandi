import datetime as dt

import pandas as pd
import pytest
import requests

from mandi.coverage import recommend, series_coverage
from mandi.landing import read_raw, write_raw
from mandi.normalize import add_keys, make_key
from mandi.schema import to_canonical
from mandi.sources.base import SourceError
from mandi.sources.bulk_csv import BulkCsvSource
from mandi.sources.datagov import DataGovSource

ALIASES = {"commodity": {"soyabean": "soybean"}, "market": {}}


# ---------- normalization / schema ----------
def test_make_key_strips_case_punctuation_and_aliases():
    assert make_key("  Soyabean ", ALIASES["commodity"]) == "soybean"
    assert make_key("Indore (F&V)") == "indore fv"
    assert make_key(None) is None


def test_to_canonical_keeps_bad_values_as_nan_not_dropped():
    df = pd.DataFrame({
        "market": [" Indore "], "commodity": ["Wheat"], "arrival_date": ["15/12/2026"],
        "min_price": ["abc"], "max_price": ["2600"], "modal_price": ["2500"],
    })
    out = to_canonical(df, "t")
    assert len(out) == 1
    assert out["arrival_date"].iat[0] == dt.date(2026, 12, 15)
    assert pd.isna(out["min_price"].iat[0])
    assert out["market"].iat[0] == "Indore"
    assert out["source"].iat[0] == "t"


def test_parse_dates_does_not_swap_day_and_month():
    from mandi.schema import parse_dates
    s = pd.Series(["2026-12-11", "2026-12-11 00:00:00", "11/12/2026", "05-Jan-2026", "junk", None])
    got = list(parse_dates(s))
    assert got[:3] == [dt.date(2026, 12, 11)] * 3
    assert got[3] == dt.date(2026, 1, 5)
    assert pd.isna(got[4]) and pd.isna(got[5])


# ---------- landing ----------
def _frame(prices, day="2026-12-01"):
    return to_canonical(pd.DataFrame({
        "state": "Madhya Pradesh", "district": "Indore", "market": "Indore",
        "commodity": "Wheat", "variety": "Lokwan", "grade": "FAQ",
        "arrival_date": day, "min_price": prices, "max_price": prices, "modal_price": prices,
    }), "src")


def test_landing_merge_is_idempotent_but_keeps_conflicting_prices(tmp_path):
    write_raw(_frame([2500]), tmp_path)
    write_raw(_frame([2500]), tmp_path)                 # identical re-ingest: no change
    assert len(read_raw(tmp_path)) == 1
    write_raw(_frame([2700]), tmp_path)                 # same key, different price: both kept
    assert sorted(read_raw(tmp_path)["modal_price"]) == [2500, 2700]


def test_landing_replace_overwrites_the_day_and_keeps_repeats_as_received(tmp_path):
    write_raw(_frame([2500, 2500]), tmp_path, replace=True)
    assert len(read_raw(tmp_path)) == 2
    write_raw(_frame([2700]), tmp_path, replace=True)
    got = read_raw(tmp_path)
    assert len(got) == 1 and got["modal_price"].iat[0] == 2700


def test_landing_merges_chunks_of_same_day(tmp_path):
    a, b = _frame([2500]), _frame([2600])
    b["variety"] = "Sharbati"
    write_raw(a, tmp_path)
    write_raw(b, tmp_path)
    assert len(read_raw(tmp_path)) == 2


# ---------- bulk csv ----------
def test_bulk_csv_maps_columns_and_filters(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text(
        "State,Market,Commodity,Arrival_Date,Modal_Price\n"
        "Madhya Pradesh,Indore,Wheat,01/12/2026,2500\n"
        "Gujarat,Rajkot,Wheat,01/12/2026,2400\n"
        "Madhya Pradesh,Indore,Wheat,01/11/2026,2300\n"
    )
    cols = {"State": "state", "Market": "market", "Commodity": "commodity",
            "Arrival_Date": "arrival_date", "Modal_Price": "modal_price"}
    src = BulkCsvSource("bulk", p, cols)
    df = pd.concat(src.fetch(start=dt.date(2026, 12, 1), state="madhya pradesh"))
    assert len(df) == 1 and df["modal_price"].iat[0] == 2500


def test_bulk_csv_probe_reports_missing_file_and_bad_columns(tmp_path):
    assert not BulkCsvSource("b", tmp_path / "nope.csv", {"A": "state"}).probe().ok
    p = tmp_path / "x.csv"
    p.write_text("Foo,Bar\n1,2\n")
    r = BulkCsvSource("b", p, {"State": "state"}).probe()
    assert not r.ok and "mapped columns" in r.detail


# ---------- data.gov.in ----------
class FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code, self._p = status, payload

    def json(self):
        if self._p is None:
            raise ValueError("no json")
        return self._p


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append(params)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


REC = {"state": "Madhya Pradesh", "district": "Indore", "market": "Indore",
       "commodity": "Wheat", "variety": "Lokwan", "grade": "FAQ",
       "arrival_date": "15/12/2026", "Min_x0020_Price": "2400",
       "Max_x0020_Price": "2600", "Modal_x0020_Price": "2500"}


def _src(responses, **kw):
    return DataGovSource("dg", "rid", "key", session=FakeSession(responses), sleep=lambda s: None, **kw)


DAY = dt.date(2026, 12, 15)
EMPTY = {"records": [], "total": 0}


def test_datagov_fetch_day_parses_fields_and_pages_until_empty():
    s = _src([FakeResp(200, {"records": [REC], "total": 2}),
              FakeResp(200, {"records": [dict(REC, market="Ujjain")], "total": 2}),
              FakeResp(200, EMPTY)], page_size=1)
    df = pd.concat(s.fetch_day(DAY, state="Madhya Pradesh"))
    assert sorted(df["market"]) == ["Indore", "Ujjain"]
    assert df["modal_price"].tolist() == [2500, 2500]
    first = s.session.calls[0]
    assert first["filters[state.keyword]"] == "Madhya Pradesh"
    assert first["filters[Arrival_Date]"] == "15/12/2026"
    assert [c["offset"] for c in s.session.calls] == [0, 1, 2]


def test_datagov_fetch_day_retries_then_succeeds():
    s = _src([FakeResp(503), requests.ConnectionError("boom"),
              FakeResp(200, {"records": [REC]}), FakeResp(200, EMPTY)])
    assert len(pd.concat(s.fetch_day(DAY))) == 1


def test_datagov_fetch_day_refuses_when_server_ignores_date_filter():
    s = _src([FakeResp(200, {"records": [dict(REC, arrival_date="01/12/2006")]})])
    with pytest.raises(SourceError, match="ignored the date filter"):
        list(s.fetch_day(DAY))


def test_datagov_fetch_walks_each_day_in_range():
    s = _src([FakeResp(200, {"records": [REC]}), FakeResp(200, EMPTY),   # 15 Dec
              FakeResp(200, EMPTY)])                                      # 16 Dec
    df = pd.concat(s.fetch(start=DAY, end=dt.date(2026, 12, 16)))
    assert len(df) == 1
    assert [c["filters[Arrival_Date]"] for c in s.session.calls] == [
        "15/12/2026", "15/12/2026", "16/12/2026"]


def test_datagov_uses_legacy_state_filter_before_cutover():
    old = _src([FakeResp(200, {"records": [dict(REC, arrival_date="31/10/2025")], "total": 1}),
                FakeResp(200, EMPTY)])
    list(old.fetch_day(dt.date(2025, 10, 31), state="Madhya Pradesh"))
    assert old.session.calls[0]["filters[State]"] == "Madhya Pradesh"
    assert "filters[state.keyword]" not in old.session.calls[0]

    new = _src([FakeResp(200, EMPTY)])
    list(new.fetch_day(dt.date(2025, 11, 1), state="Madhya Pradesh"))
    assert new.session.calls[0]["filters[state.keyword]"] == "Madhya Pradesh"
    assert "filters[State]" not in new.session.calls[0]


def test_datagov_fetch_day_retries_a_silently_empty_page():
    # attempt 1: server says 2 rows exist but returns an empty page; attempt 2 is fine
    s = _src([FakeResp(200, {"records": [], "total": 2}),
              FakeResp(200, {"records": [REC, dict(REC, market="Ujjain")], "total": 2}),
              FakeResp(200, EMPTY)])
    assert len(pd.concat(s.fetch_day(DAY))) == 2


def test_datagov_fetch_day_raises_if_always_empty_despite_total():
    s = _src([FakeResp(200, {"records": [], "total": 7})] * 3)
    with pytest.raises(SourceError, match="reports 7"):
        list(s.fetch_day(DAY))


def test_datagov_fetch_day_keeps_partial_data_with_warning_after_retries(capsys):
    short = [FakeResp(200, {"records": [REC], "total": 5}), FakeResp(200, EMPTY)] * 3
    s = _src(short)
    assert len(pd.concat(s.fetch_day(DAY))) == 1
    assert "got 1 of 5" in capsys.readouterr().err


def test_datagov_count_day_reads_total():
    s = _src([FakeResp(200, {"records": [REC], "total": 862})])
    assert s.count_day(DAY, "Madhya Pradesh") == 862
    assert s.session.calls[0]["limit"] == 1


def test_datagov_gives_up_after_retries():
    s = _src([FakeResp(500)] * 4, max_retries=4)
    r = s.probe()
    assert not r.ok and "gave up" in r.detail


@pytest.mark.parametrize("status", [401, 403, 404])
def test_datagov_non_retryable_errors_fail_fast(status):
    s = _src([FakeResp(status)])
    r = s.probe()
    assert not r.ok and len(s.session.calls) == 1


def test_datagov_probe_flags_missing_key_and_empty_response():
    assert "API key missing" in DataGovSource("dg", "rid", None).probe().detail
    assert "no records" in _src([FakeResp(200, {"records": [], "total": 0})]).probe().detail


def test_datagov_probe_asks_for_newest_first_and_falls_back_if_rejected():
    s = _src([FakeResp(200, {"records": [REC], "total": 1})])
    r = s.probe()
    assert r.ok and r.detail == "ok" and r.latest_date == DAY
    assert s.session.calls[0]["sort[Arrival_Date]"] == "desc"

    s2 = _src([FakeResp(400), FakeResp(200, {"records": [REC], "total": 1})])
    r2 = s2.probe()
    assert r2.ok and "sort unavailable" in r2.detail
    assert "sort[Arrival_Date]" not in s2.session.calls[1]


# ---------- resumable backfill ----------
class FakeDaySource:
    name = "fake"

    def __init__(self, fail_days=()):
        self.fail_days, self.calls, self.counts = set(fail_days), [], {}

    def count_day(self, day, state=None):
        return self.counts.get(day, 1)  # each fake day holds exactly 1 row

    def fetch_day(self, day, state=None):
        self.calls.append(day)
        if day in self.fail_days:
            raise SourceError("boom")
        yield to_canonical(pd.DataFrame({
            "state": "Madhya Pradesh", "district": "Indore", "market": "Indore",
            "commodity": "Wheat", "variety": "Lokwan", "grade": "FAQ",
            "arrival_date": day.isoformat(), "min_price": 1, "max_price": 3, "modal_price": 2,
        }, index=[0]), "fake")


def test_backfill_skips_landed_days_but_refreshes_recent_ones(tmp_path):
    from mandi.backfill import land
    today = dt.date.today()
    start = today - dt.timedelta(days=10)
    src = FakeDaySource()
    rows, files, failed = land(src, start, today, "MP", str(tmp_path), progress=lambda m: None)
    assert (rows, files, failed) == (11, 11, []) and len(src.calls) == 11

    src2 = FakeDaySource()
    land(src2, start, today, "MP", str(tmp_path), refresh_days=3, progress=lambda m: None)
    assert set(src2.calls) == {today - dt.timedelta(days=i) for i in (0, 1, 2)}


def test_backfill_verify_refetches_only_short_or_missing_days(tmp_path):
    from mandi.backfill import land
    today = dt.date.today()
    start = today - dt.timedelta(days=10)
    land(FakeDaySource(), start, today, "MP", str(tmp_path), progress=lambda m: None)

    short = today - dt.timedelta(days=7)    # server now says this day has 5 rows, we stored 1
    gone = today - dt.timedelta(days=6)     # day-file lost
    from mandi.landing import _path
    from pathlib import Path
    _path(Path(tmp_path), "fake", gone).unlink()

    src = FakeDaySource()
    src.counts[short] = 5
    land(src, start, today, "MP", str(tmp_path), progress=lambda m: None, verify=True)
    refetched = {d for d in src.calls if d <= today - dt.timedelta(days=3)}
    assert refetched == {short, gone}


def test_backfill_verify_prints_a_heartbeat_while_skipping_complete_days(tmp_path):
    from mandi.backfill import land
    today = dt.date.today()
    start = today - dt.timedelta(days=60)
    land(FakeDaySource(), start, today, "MP", str(tmp_path), progress=lambda m: None)
    msgs = []
    land(FakeDaySource(), start, today, "MP", str(tmp_path), progress=msgs.append, verify=True)
    assert any("complete days checked so far" in m for m in msgs)


def test_backfill_verify_skips_days_the_server_says_are_empty(tmp_path):
    from mandi.backfill import land
    today = dt.date.today()
    empty = today - dt.timedelta(days=8)
    src = FakeDaySource()
    src.counts[empty] = 0
    land(src, today - dt.timedelta(days=10), today, "MP", str(tmp_path),
         progress=lambda m: None, verify=True)
    assert empty not in src.calls


def test_backfill_records_failed_days_and_continues(tmp_path):
    from mandi.backfill import land
    today = dt.date.today()
    bad = today - dt.timedelta(days=5)
    src = FakeDaySource(fail_days={bad})
    rows, files, failed = land(src, today - dt.timedelta(days=9), today, "MP", str(tmp_path),
                               progress=lambda m: None)
    assert failed == [bad] and rows == 9


def test_backfill_stops_after_consecutive_failures(tmp_path):
    from mandi.backfill import land
    today = dt.date.today()
    src = FakeDaySource(fail_days={today - dt.timedelta(days=i) for i in range(30)})
    with pytest.raises(SourceError, match="in a row"):
        land(src, today - dt.timedelta(days=20), today, "MP", str(tmp_path), progress=lambda m: None)
    assert len(src.calls) == 5


# ---------- market renames ----------
def test_market_key_ignores_trailing_apmc():
    from mandi.normalize import market_key
    assert market_key("Hubli (Amaragol)") == market_key("Hubli (Amaragol) APMC")
    assert market_key("Kalapipal(F&V)") == market_key("Kalapipal(F&V) APMC") == "kalapipalfv"
    assert market_key("Indore APMC") == "indore"
    assert market_key("APMC") == "apmc"          # a market literally called APMC is untouched
    assert market_key(None) is None


def test_coverage_merges_a_market_across_the_apmc_rename():
    days_old = pd.date_range("2025-10-01", periods=10).date
    days_new = pd.date_range("2025-11-01", periods=10).date
    rows = [("Indore", "Wheat", d) for d in days_old] + [("Indore APMC", "Wheat", d) for d in days_new]
    df = add_keys(pd.DataFrame(rows, columns=["market", "commodity", "arrival_date"]).assign(
        state="Madhya Pradesh", district="x"), {"commodity": {}, "market": {}})
    cov = series_coverage(df, window_days=45)
    assert len(cov) == 1                       # one market, not two
    assert cov["days_reported"].iat[0] == 20
    assert cov["longest_gap_days"].iat[0] == 21    # 11 Oct .. 31 Oct unreported


def test_recommend_uses_per_commodity_overrides_and_selection_doc_is_plain_yaml():
    import yaml
    from mandi.coverage import recommend, selection_doc
    cov = pd.DataFrame({
        "market_key": ["a", "b", "c", "d"],
        "commodity_key": ["wheat", "wheat", "tomato", "tomato"],
        "district": ["x", None, "y", "z"],
        "coverage": [0.9, 0.5, 0.56, 0.52],
    })
    rec = recommend(cov, ["wheat", "tomato"], min_cov=0.6, per_commodity=5, overrides={"tomato": 0.5})
    assert rec["market_key"].tolist() == ["a", "c", "d"]          # tomato gets the lower bar, wheat does not
    doc = selection_doc(rec, "Madhya Pradesh", 1095)
    assert yaml.safe_load(yaml.safe_dump(doc))["series"]["tomato"][0] == {
        "market": "c", "district": "y", "coverage": 0.56}


def test_name_gaps_finds_unmatched_renames():
    from mandi.coverage import name_gaps
    cut = dt.date(2025, 11, 1)
    df = pd.DataFrame({
        "market_key": ["a", "kothamangalam town", "kothamangalam town ii", "stable"],
        "arrival_date": [dt.date(2025, 10, 1), dt.date(2025, 10, 5), dt.date(2025, 11, 5), dt.date(2025, 10, 1)],
    })
    df = pd.concat([df, pd.DataFrame({"market_key": ["stable"], "arrival_date": [dt.date(2025, 12, 1)]})])
    total, old, new, pairs = name_gaps(df, cut)
    assert total == 4 and old == ["a", "kothamangalam town"] and new == ["kothamangalam town ii"]
    assert [(p[0], p[1]) for p in pairs] == [("kothamangalam town", "kothamangalam town ii")]


# ---------- coverage ----------
def test_coverage_ranking_and_gaps():
    days = pd.date_range("2026-11-01", periods=30).date
    rows = []
    for d in days:  # Indore: every day
        rows.append(("Indore", "Wheat", d))
    for d in days[::3]:  # Ujjain: every third day
        rows.append(("Ujjain", "Wheat", d))
    df = add_keys(
        pd.DataFrame(rows, columns=["market", "commodity", "arrival_date"]).assign(
            state="Madhya Pradesh", district="x"),
        {"commodity": {}, "market": {}},
    )
    cov = series_coverage(df, window_days=30)
    indore = cov[cov["market_key"] == "indore"].iloc[0]
    ujjain = cov[cov["market_key"] == "ujjain"].iloc[0]
    assert indore["coverage"] == 1.0 and indore["longest_gap_days"] == 0
    assert ujjain["longest_gap_days"] == 2 and ujjain["coverage"] == 0.333
    rec = recommend(cov, ["wheat"], min_cov=0.5, per_commodity=5)
    assert rec["market_key"].tolist() == ["indore"]
