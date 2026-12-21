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


# ---------- landing ----------
def _frame(prices, day="2026-12-01"):
    return to_canonical(pd.DataFrame({
        "state": "Madhya Pradesh", "district": "Indore", "market": "Indore",
        "commodity": "Wheat", "variety": "Lokwan", "grade": "FAQ",
        "arrival_date": day, "min_price": prices, "max_price": prices, "modal_price": prices,
    }), "src")


def test_landing_is_idempotent_and_latest_wins(tmp_path):
    write_raw(_frame([2500]), tmp_path)
    write_raw(_frame([2500]), tmp_path)
    assert len(read_raw(tmp_path)) == 1
    write_raw(_frame([2700]), tmp_path)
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


def test_datagov_parses_legacy_field_names_and_paginates():
    s = _src([FakeResp(200, {"records": [REC], "total": 2}),
              FakeResp(200, {"records": [dict(REC, market="Ujjain")], "total": 2})], page_size=1)
    df = pd.concat(s.fetch(state="Madhya Pradesh"))
    assert sorted(df["market"]) == ["Indore", "Ujjain"]
    assert df["modal_price"].tolist() == [2500, 2500]
    assert s.session.calls[0]["filters[state.keyword]"] == "Madhya Pradesh"


def test_datagov_retries_then_succeeds():
    s = _src([FakeResp(503), requests.ConnectionError("boom"),
              FakeResp(200, {"records": [REC], "total": 1})])
    assert len(pd.concat(s.fetch())) == 1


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


def test_datagov_date_filter_is_client_side():
    s = _src([FakeResp(200, {"records": [REC, dict(REC, arrival_date="01/12/2026")], "total": 2})])
    df = pd.concat(s.fetch(start=dt.date(2026, 12, 10)))
    assert len(df) == 1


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
