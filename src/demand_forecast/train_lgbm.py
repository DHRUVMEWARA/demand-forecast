"""Train a first LightGBM model on store-family rows; score on daily totals (same as baselines)."""
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.features import FEATURE_COLS, build_features  # noqa: E402
from demand_forecast.metrics import mape, rmse  # noqa: E402

DB_PATH = ROOT / "data" / "store_sales.db"
DOCS = ROOT / "docs"
START = "2016-01-01"                        # enough history for 28-day lags, keeps it fast
VAL_START, VAL_END = "2017-07-31", "2017-08-15"
CAT_COLS = ["store_nbr", "family"]
X_COLS = FEATURE_COLS + CAT_COLS


def load():
    with sqlite3.connect(DB_PATH) as conn:
        sales = pd.read_sql(
            "SELECT date, store_nbr, family, sales, onpromotion FROM train WHERE date >= ?",
            conn, params=[START], parse_dates=["date"])
        holidays = pd.read_sql("SELECT * FROM holidays_events", conn)
    return sales, holidays


def main():
    sales, holidays = load()
    df = build_features(sales, holidays)
    df = df.dropna(subset=FEATURE_COLS)     # first 28 days of each store-family have no lags
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train = df[df["date"] < VAL_START]
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    print(f"train rows: {len(train):,} | val rows: {len(val):,} | val days: {val['date'].nunique()}")

    model = LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42, verbose=-1)
    model.fit(train[X_COLS], train["sales"])
    val["pred"] = model.predict(val[X_COLS]).clip(min=0)   # sales can't be negative

    # Score on daily totals so the number is comparable with the baselines
    daily = val.groupby("date")[["sales", "pred"]].sum()
    val_mape = mape(daily["sales"], daily["pred"])
    val_rmse = rmse(daily["sales"], daily["pred"])
    print(f"LightGBM -> val MAPE {val_mape:.2f}%, RMSE {val_rmse:,.0f}")
    print(f"Row for docs/baseline_results.md:\n| LightGBM (first model, untuned) | {val_mape:.2f} | {val_rmse:,.0f} |")

    # Feature importance (gain = how much each feature reduced the error)
    imp = (pd.Series(model.booster_.feature_importance("gain"), index=X_COLS)
             .sort_values(ascending=True))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values / imp.sum() * 100)
    ax.set_title("LightGBM feature importance (share of total gain, %)")
    ax.set_xlabel("% of total gain")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(DOCS / "lgbm_feature_importance.png", dpi=150)

    top5 = imp.sort_values(ascending=False).head(5)
    print("\nTop 5 features (share of gain):")
    for name, v in top5.items():
        print(f"- {name}: {v / imp.sum():.1%}")


if __name__ == "__main__":
    main()
    EXPERIMENT = "demand-forecast"
PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "random_state": 42}


def setup_mlflow():
    """Store runs in mlflow.db at the repo root (same place `mlflow ui` reads)."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(EXPERIMENT)
    
    def main():
    setup_mlflow()
    sales, holidays = load()
    df = build_features(sales, holidays)
    df = df.dropna(subset=FEATURE_COLS)
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train = df[df["date"] < VAL_START]
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    print(f"train rows: {len(train):,} | val rows: {len(val):,} | val days: {val['date'].nunique()}")

    with mlflow.start_run(run_name="lgbm-untuned"):
        mlflow.log_params({**PARAMS, "model": "LightGBM", "train_start": START,
                           "val_start": VAL_START, "val_end": VAL_END,
                           "n_features": len(X_COLS)})

        model = LGBMRegressor(**PARAMS, verbose=-1)
        model.fit(train[X_COLS], train["sales"])
        val["pred"] = model.predict(val[X_COLS]).clip(min=0)

        daily = val.groupby("date")[["sales", "pred"]].sum()
        val_mape = mape(daily["sales"], daily["pred"])
        val_rmse = rmse(daily["sales"], daily["pred"])
        mlflow.log_metrics({"val_mape": val_mape, "val_rmse": val_rmse})
        print(f"LightGBM -> val MAPE {val_mape:.2f}%, RMSE {val_rmse:,.0f}")
        print(f"Row for docs/baseline_results.md:\n| LightGBM (untuned) | {val_mape:.2f} | {val_rmse:,.0f} |")

        imp = (pd.Series(model.booster_.feature_importance("gain"), index=X_COLS)
                 .sort_values(ascending=True))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp.index, imp.values / imp.sum() * 100)
        ax.set_title("LightGBM feature importance (share of total gain, %)")
        ax.set_xlabel("% of total gain")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        plot_path = DOCS / "lgbm_feature_importance.png"
        fig.savefig(plot_path, dpi=150)
        mlflow.log_artifact(str(plot_path))   # file must exist first

        print("\nTop 5 features (share of gain):")
        for name, v in imp.sort_values(ascending=False).head(5).items():
            print(f"- {name}: {v / imp.sum():.1%}") 
            
            