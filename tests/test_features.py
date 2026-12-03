import numpy as np
import pandas as pd
import pytest

from demand_forecast.features import FEATURE_COLS, GROUP, build_features

KEYS = ["date"] + GROUP


@pytest.fixture
def sales():
    dates = pd.date_range("2017-01-01", periods=60, freq="D")
    rows = []
    for store, fam in [(1, "GROCERY I"), (2, "BEVERAGES")]:
        for i, d in enumerate(dates):
            rows.append({"date": d, "store_nbr": store, "family": fam,
                         "sales": float(100 * store + i), "onpromotion": i % 3})
    return pd.DataFrame(rows).sample(frac=1, random_state=0)  # shuffled on purpose


@pytest.fixture
def holidays():
    return pd.DataFrame({
        "date": ["2017-01-01", "2017-02-27", "2017-01-20", "2017-01-21"],
        "type": ["Holiday", "Holiday", "Holiday", "Work Day"],
        "locale": ["National", "National", "Local", "National"],
        "transferred": [False, True, False, False],
    })


def row(feats, store, date):
    r = feats[(feats["store_nbr"] == store) & (feats["date"] == pd.Timestamp(date))]
    assert len(r) == 1
    return r.iloc[0]


def test_lag_values(sales, holidays):
    f = build_features(sales, holidays)
    r = row(f, 1, "2017-02-15")                   # day index 45 -> sales 145
    assert r["lag_16"] == 129 and r["lag_21"] == 124
    assert r["lag_28"] == 117 and r["lag_35"] == 110


def test_rolling_excludes_forecast_window(sales, holidays):
    f = build_features(sales, holidays)
    r = row(f, 1, "2017-02-15")
    assert r["roll_mean_7"] == pytest.approx(np.mean(range(123, 130)))    # days 16-22 before
    assert r["roll_mean_28"] == pytest.approx(np.mean(range(102, 130)))   # days 16-43 before


def test_groups_do_not_mix(sales, holidays):
    f = build_features(sales, holidays)
    for _, g in f.groupby(GROUP):
        assert g["lag_16"].iloc[:16].isna().all()
        assert g["lag_16"].iloc[16:].notna().all()


def test_no_future_leakage(sales, holidays):
    """Changing sales on/after a cutoff must not change any feature up to that cutoff."""
    cutoff = pd.Timestamp("2017-02-10")
    before = build_features(sales, holidays)

    tampered = sales.copy()
    tampered.loc[tampered["date"] >= cutoff, "sales"] = 1e9
    after = build_features(tampered, holidays)

    def upto(f):
        return f[f["date"] <= cutoff].set_index(KEYS).sort_index()[FEATURE_COLS]

    pd.testing.assert_frame_equal(upto(before), upto(after))


def test_no_leak_inside_forecast_window(sales, holidays):
    """Sales from the cutoff onward must not change features of the next 15 days."""
    cutoff = pd.Timestamp("2017-02-10")
    before = build_features(sales, holidays)

    tampered = sales.copy()
    tampered.loc[tampered["date"] >= cutoff, "sales"] = 1e9
    after = build_features(tampered, holidays)

    def window(f):
        m = f["date"] <= cutoff + pd.Timedelta(days=15)
        return f[m].set_index(KEYS).sort_index()[FEATURE_COLS]

    pd.testing.assert_frame_equal(window(before), window(after))


def test_calendar_and_holiday(sales, holidays):
    f = build_features(sales, holidays)
    assert row(f, 1, "2017-01-15")["is_payday"] == 1
    assert row(f, 1, "2017-01-31")["is_payday"] == 1    # last day of month
    assert row(f, 1, "2017-01-16")["is_payday"] == 0
    assert row(f, 1, "2017-01-01")["is_holiday"] == 1   # national
    assert row(f, 1, "2017-02-27")["is_holiday"] == 0   # transferred -> skipped
    assert row(f, 1, "2017-01-20")["is_holiday"] == 0   # local -> skipped
    assert row(f, 1, "2017-01-21")["is_holiday"] == 0   # work day -> skipped
    assert row(f, 1, "2017-01-02")["dayofweek"] == 0    # Monday
