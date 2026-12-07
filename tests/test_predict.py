import pandas as pd

from demand_forecast.predict import X_COLS, forecast_window, load_best_params


def make_sales():
    dates = pd.date_range("2017-01-01", periods=120, freq="D")
    rows = [{"date": d, "store_nbr": s, "family": f, "sales": float(50 * s + (i % 7) * 5 + i * 0.5),
             "onpromotion": i % 3}
            for s, f in [(1, "GROCERY I"), (2, "BEVERAGES")] for i, d in enumerate(dates)]
    return pd.DataFrame(rows)


def make_holidays():
    return pd.DataFrame({"date": ["2017-01-01"], "type": ["Holiday"],
                         "locale": ["National"], "transferred": [False]})


def test_forecast_window_shape_and_no_negatives():
    params = {"n_estimators": 20, "min_child_samples": 5, "random_state": 0, "verbose": -1}
    val = forecast_window(make_sales(), make_holidays(), "2017-04-15", "2017-04-30", params)
    assert set(val.columns) == {"date", "store_nbr", "family", "sales", "pred"}
    assert val["date"].nunique() == 16 and len(val) == 32
    assert val["date"].min() == pd.Timestamp("2017-04-15")
    assert (val["pred"] >= 0).all()


def test_best_params_load():
    p = load_best_params()
    assert p["n_estimators"] == 1500 and p["random_state"] == 42 and "num_leaves" in p
    assert len(X_COLS) == 13


def test_make_sample(tmp_path):
    import sqlite3

    from demand_forecast.make_sample import make_sample

    src, out = tmp_path / "full.db", tmp_path / "sample.db"
    with sqlite3.connect(src) as c:
        make_sales().assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_sql("train", c, index=False)
        make_holidays().to_sql("holidays_events", c, index=False)
    n = make_sample(src, out, [1], start="2017-02-01")
    with sqlite3.connect(out) as c:
        stores = {r[0] for r in c.execute("SELECT DISTINCT store_nbr FROM train")}
        first = c.execute("SELECT MIN(date) FROM train").fetchone()[0]
        n_hol = c.execute("SELECT COUNT(*) FROM holidays_events").fetchone()[0]
    assert stores == {1} and first >= "2017-02-01" and n > 0 and n_hol == 1


def test_wape():
    import numpy as np

    from demand_forecast.metrics import wape

    assert wape([100, 100], [90, 120]) == 15.0          # (10 + 20) / 200
    assert wape([1, 0, 3], [1, 0, 3]) == 0
    assert np.isnan(wape([0, 0], [1, 2]))


def test_export_forecast_roundtrip(tmp_path):
    from demand_forecast.export_forecast import export_forecast

    params = {"n_estimators": 20, "min_child_samples": 5, "random_state": 0, "verbose": -1}
    out = tmp_path / "f.csv.gz"
    export_forecast(make_sales(), make_holidays(), params, out=out, val_start="2017-04-15",
                    val_end="2017-04-30", chart_start="2017-04-01")
    data = pd.read_csv(out, parse_dates=["date"])
    assert list(data.columns) == ["date", "store_nbr", "family", "sales", "pred"]
    assert data["date"].min() == pd.Timestamp("2017-04-01")
    in_val = data["date"] >= "2017-04-15"
    assert data.loc[in_val, "pred"].notna().all() and data.loc[~in_val, "pred"].isna().all()
