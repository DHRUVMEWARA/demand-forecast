"""Demand forecast demo. Run from the repo root:  streamlit run app/streamlit_app.py

Loads the saved forecast app/forecast_data.csv.gz (see export_forecast.py) so it starts instantly.
Without it, falls back to training the tuned LightGBM from data/store_sales.db (or the sample DB).
Pick a store and product family to compare the 16-day forecast with actual sales and with the
28-day moving-average baseline.
"""
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.metrics import mape, rmse, wape
from demand_forecast.predict import forecast_window, load_best_params

ARTIFACT = ROOT / "app" / "forecast_data.csv.gz"     # saved forecast, committed to the repo
FULL_DB = ROOT / "data" / "store_sales.db"
SAMPLE_DB = ROOT / "app" / "sample_store_sales.db"   # small subset committed to the repo
USE_ARTIFACT = ARTIFACT.exists() and not os.environ.get("DEMAND_DB")
DB_PATH = Path(os.environ.get("DEMAND_DB") or (FULL_DB if FULL_DB.exists() else SAMPLE_DB))
USING_SAMPLE = not USE_ARTIFACT and DB_PATH == SAMPLE_DB
START = "2016-01-01"
VAL_START, VAL_END = "2017-07-31", "2017-08-15"
ALL = "All"

st.set_page_config(page_title="Demand Forecast", layout="wide")
st.title("Demand Forecast: 16 days ahead")

if not USE_ARTIFACT and not DB_PATH.exists():
    st.error(f"Database not found at {DB_PATH}. Follow 'Get the data' in the README first "
             "(or run src/demand_forecast/make_sample.py to create the sample).")
    st.stop()
if USING_SAMPLE:
    st.info("Running on a small sample (8 stores, all product families, 2016 onwards). "
            "Numbers differ from the full-data results in the README.")


@st.cache_resource(show_spinner="Loading the forecast (trains the model if no saved forecast)...")
def load_forecast():
    if USE_ARTIFACT:
        data = pd.read_csv(ARTIFACT, parse_dates=["date"])
        return data.dropna(subset=["pred"]), data[["date", "store_nbr", "family", "sales"]]
    with sqlite3.connect(DB_PATH) as conn:
        sales = pd.read_sql(
            "SELECT date, store_nbr, family, sales, onpromotion FROM train WHERE date >= ?",
            conn, params=[START], parse_dates=["date"])
        holidays = pd.read_sql("SELECT * FROM holidays_events", conn)
    val = forecast_window(sales, holidays, VAL_START, VAL_END, load_best_params())
    history = sales[["date", "store_nbr", "family", "sales"]]
    return val, history


val, history = load_forecast()

stores = [ALL] + sorted(val["store_nbr"].unique().tolist())
families = [ALL] + sorted(val["family"].astype(str).unique().tolist())
store = st.sidebar.selectbox("Store", stores)
family = st.sidebar.selectbox("Product family", families)


def pick(df):
    if store != ALL:
        df = df[df["store_nbr"] == store]
    if family != ALL:
        df = df[df["family"].astype(str) == family]
    return df


v = pick(val).groupby("date")[["sales", "pred"]].sum()
h = pick(history).groupby("date")["sales"].sum()
ma28 = h[h.index < VAL_START].iloc[-28:].mean()   # flat 28-day average, same baseline as the notebook
v["MA28 baseline"] = ma28

LOW_VOLUME = 20   # units/day below which MAPE is unreliable
if v["sales"].mean() < LOW_VOLUME:
    st.warning(f"Low volume: this selection averages {v['sales'].mean():.1f} units/day. MAPE swings "
               "wildly on small numbers, so look at WAPE instead.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model MAPE", f"{mape(v['sales'], v['pred']):.1f}%")
c2.metric("Baseline MAPE (28-day average)", f"{mape(v['sales'], v['MA28 baseline']):.1f}%")
c3.metric("Model WAPE", f"{wape(v['sales'], v['pred']):.1f}%",
          help="Total absolute error divided by total sales. Stable on small series.")
c4.metric("Model RMSE (sales/day)", f"{rmse(v['sales'], v['pred']):,.0f}")

past = h.loc["2017-06-15":VAL_START].iloc[:-1].rename("Actual")
chart = pd.concat([past, v.rename(columns={"sales": "Actual", "pred": "Forecast"})[
    ["Actual", "Forecast", "MA28 baseline"]]]).sort_index()
st.line_chart(chart)
st.caption(f"Validation window {VAL_START} to {VAL_END}. Store: {store}, family: {family}. "
           "Single store-family series are noisier than the all-stores total.")
