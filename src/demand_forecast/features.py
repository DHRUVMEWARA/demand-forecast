"""Feature engineering for Store Sales (one row per date x store_nbr x family)."""
import pandas as pd

GROUP = ["store_nbr", "family"]
HORIZON = 16                  # we forecast 16 days ahead
LAGS = (16, 21, 28, 35)       # every lag >= HORIZON, so no future data
WINDOWS = (7, 28)

LAG_COLS = [f"lag_{l}" for l in LAGS] + [f"roll_mean_{w}" for w in WINDOWS]
CALENDAR_COLS = ["dayofweek", "month", "is_payday", "is_holiday", "onpromotion"]
FEATURE_COLS = LAG_COLS + CALENDAR_COLS


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lags and rolling means of past sales, computed separately per store-family.

    Rolling means use sales.shift(HORIZON), so a row never sees sales from the forecast window.
    """
    df = df.sort_values(GROUP + ["date"]).reset_index(drop=True)
    g = df.groupby(GROUP, sort=False)["sales"]

    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)

    past = g.shift(HORIZON)  # only sales from 16+ days ago
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = past.groupby([df[c] for c in GROUP], sort=False).transform(
            lambda s, w=w: s.rolling(w, min_periods=w).mean()
        )
    return df


def national_holiday_dates(holidays: pd.DataFrame) -> pd.Series:
    """Dates of national holidays actually celebrated (transferred=True rows skipped).

    'Work Day' rows are make-up working days, not holidays, so they are skipped too.
    """
    transferred = holidays["transferred"].astype(str).str.lower().isin(["true", "1"])
    mask = (holidays["locale"] == "National") & ~transferred & (holidays["type"] != "Work Day")
    return pd.to_datetime(holidays.loc[mask, "date"]).drop_duplicates()


def add_calendar_features(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = pd.to_datetime(df["date"])
    df["dayofweek"] = d.dt.dayofweek            # 0 = Monday
    df["month"] = d.dt.month
    df["is_payday"] = ((d.dt.day == 15) | d.dt.is_month_end).astype(int)
    df["is_holiday"] = d.isin(national_holiday_dates(holidays)).astype(int)
    df["onpromotion"] = df["onpromotion"].fillna(0).astype(int)  # known in advance -> no leak
    return df


def build_features(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    """Full feature table. Input needs: date, store_nbr, family, sales, onpromotion."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = add_lag_features(df)
    df = add_calendar_features(df, holidays)
    return df