import datetime as dt

import pandas as pd

from mandi.audit import audit_day, landed_days, pick_samples
from mandi.landing import write_raw
from mandi.schema import to_canonical

DAY = dt.date(2026, 12, 1)


def _rows(prices):
    return to_canonical(pd.DataFrame({
        "state": "Madhya Pradesh", "district": "Indore", "market": "Indore", "commodity": "Wheat",
        "variety": "Lokwan", "grade": "FAQ", "arrival_date": DAY.isoformat(),
        "min_price": prices, "max_price": prices, "modal_price": prices,
    }), "fake")


class FakeSrc:
    name = "fake"

    def __init__(self, prices):
        self.prices = prices

    def count_day(self, day, state=None):
        return len(self.prices)

    def fetch_day(self, day, state=None):
        yield _rows(self.prices)


def test_audit_counts_exact_repeats_and_raw_keeps_them(tmp_path):
    write_raw(_rows([2500, 2500]), tmp_path, replace=True)
    r = audit_day(FakeSrc([2500, 2500]), DAY, "MP", str(tmp_path), "fake")
    assert (r["server"], r["fetched"], r["unique"], r["stored"], r["conflicts"]) == (2, 2, 1, 2, 0)


def test_audit_flags_repeats_with_different_prices_and_shows_examples(tmp_path):
    write_raw(_rows([2500, 2700]), tmp_path, replace=True)
    r = audit_day(FakeSrc([2500, 2700]), DAY, "MP", str(tmp_path), "fake")
    assert r["conflicts"] == 1 and r["unique"] == 1 and r["stored"] == 2
    assert sorted(r["examples"]["modal_price"]) == [2500, 2700]


def test_landed_days_and_sampling(tmp_path):
    write_raw(_rows([1]), tmp_path)
    assert landed_days(tmp_path, "fake") == [DAY]
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(100)]
    got = pick_samples(days, 5)
    assert got[0] == days[0] and got[-1] == days[-1] and len(got) == 5
