import numpy as np
import pandas as pd

from mandi.backtest import models_in, score
from mandi.features import FEATURES, build_frame, festival_gaps

FEST = np.array([pd.Timestamp("2026-11-08")], dtype="datetime64[ns]")


def _daily(prices, start="2026-01-01", crop="wheat", market="indore", flags=None):
    dates = pd.date_range(start, periods=len(prices), freq="D")
    d = pd.DataFrame({"commodity_key": crop, "market_key": market, "date": dates, "modal_price": prices})
    d["suspect_reason"] = flags if flags is not None else ""
    return d.dropna(subset=["modal_price"])


def _frame(prices, **kw):
    return build_frame(_daily(prices, **kw.pop("dkw", {})), festivals=FEST, min_history=28, **kw)


def test_features_do_not_see_the_future():
    prices = list(np.linspace(2000, 2400, 80))
    a = _frame(prices, horizons=(3,))
    b_prices = prices[:60] + [9999.0] * 20                         # change only days after origin 59
    b = _frame(b_prices, horizons=(3,))
    origin = pd.Timestamp("2026-01-01") + pd.Timedelta(days=50)
    ra = a[a["date"] == origin].iloc[0]
    rb = b[b["date"] == origin].iloc[0]
    for col in FEATURES + ["base_naive", "base_ma7"]:
        assert ra[col] == rb[col] or (np.isnan(ra[col]) and np.isnan(rb[col])), col


def test_target_is_the_price_h_days_later_and_gaps_are_dropped():
    prices = [2000.0 + i for i in range(60)]
    prices[40] = np.nan                                            # no report on day 40
    f = _frame(prices, horizons=(3,))
    row = f[f["date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=37)]
    assert row.empty                                               # target day 40 has no actual
    row = f[f["date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=36)].iloc[0]
    assert row["target"] == 2039.0 and row["base_naive"] == 2036.0


def test_days_since_report_and_lags_use_calendar_days():
    prices = [2000.0 + i for i in range(60)]
    prices[44] = np.nan
    prices[45] = np.nan
    f = _frame(prices, horizons=(1,))
    r = f[f["date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=46)].iloc[0]
    assert r["days_since_report"] == 3
    assert abs(r["ret_1"] - np.log(2046.0 / 2043.0)) < 1e-12      # day 45 as-of = day 43 price


def test_festival_gaps():
    d = pd.Series(pd.to_datetime(["2026-11-01", "2026-11-08", "2026-11-12", "2026-01-01"]))
    to_next, since = festival_gaps(d, FEST)
    assert to_next.tolist() == [7, 0, 60, 60] and since.tolist() == [60, 0, 4, 60]


def test_seasonal_baseline_uses_the_price_a_year_before_the_target():
    prices = [1000.0 + i for i in range(500)]
    f = _frame(prices, horizons=(7,))
    r = f[f["date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=400)].iloc[0]
    assert r["base_seasonal"] == prices[400 + 7 - 364]


def test_score_metrics_and_clean_split():
    prices = [100.0] * 40 + [110.0] * 40
    flags = [""] * 40 + ["local_outlier"] + [""] * 39            # the day the price steps up
    f = _frame(prices, horizons=(1,), dkw={"flags": flags})
    t = score(f, models_in(f))
    naive = t[t["model"] == "naive"].iloc[0]
    assert naive["n"] == len(f) and naive["vs_naive"] == 1.0
    assert 0 < naive["wape"] < 0.01                                # one 10% step out of 52 days
    assert np.isnan(naive["dir"])
    assert naive["wape_clean"] == 0                              # the only miss involved a flagged day


def test_pred_columns_are_scored_with_the_baselines():
    f = _frame([100.0 + (i % 5) for i in range(80)], horizons=(1,))
    f["pred_oracle"] = f["target"]
    t = score(f, models_in(f))
    oracle = t[t["model"] == "oracle"].iloc[0]
    assert oracle["wape"] == 0 and oracle["vs_naive"] == 0 and oracle["dir"] == 1.0


def test_live_features_match_training_features_for_the_same_origin():
    """Train/serve skew guard: the serving row for origin D equals the training row for D."""
    rng = np.random.default_rng(1)
    prices = list(2000 * np.exp(np.cumsum(rng.normal(0, 0.01, 120))))
    prices[70] = np.nan
    d = _daily(prices)
    full = build_frame(d, horizons=(1, 3), festivals=FEST)
    origin = pd.Timestamp("2026-01-01") + pd.Timedelta(days=90)
    live = build_frame(d[d["date"] <= origin], horizons=(1, 3), festivals=FEST, live=True)
    assert len(live) == 2 and live["target"].isna().all() and (live["date"] == origin).all()
    from mandi.features import FEATURES
    for h in (1, 3):
        a = full[(full["date"] == origin) & (full["horizon"] == h)].iloc[0]
        b = live[live["horizon"] == h].iloc[0]
        for col in FEATURES + ["base_ma7", "base_naive", "last"]:
            assert a[col] == b[col] or (np.isnan(a[col]) and np.isnan(b[col])), col
