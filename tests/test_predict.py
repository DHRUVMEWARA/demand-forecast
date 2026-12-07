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
