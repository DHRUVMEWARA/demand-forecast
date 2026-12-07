"""XGBoost on the same features and split as LightGBM; logged to MLflow."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.features import FEATURE_COLS, build_features
from demand_forecast.metrics import mape, rmse
from demand_forecast.train_lgbm import (
    CAT_COLS,
    DOCS,
    START,
    VAL_END,
    VAL_START,
    X_COLS,
    load,
    setup_mlflow,
)

PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 8,
          "tree_method": "hist", "enable_categorical": True, "random_state": 42}


def get_train_val():
    """Load data, build features and return the time-based (train, val) split."""
    sales, holidays = load()
    df = build_features(sales, holidays).dropna(subset=FEATURE_COLS)
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train = df[df["date"] < VAL_START]
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    return train, val


def daily_scores(val, pred):
    """Clip predictions at 0, sum to total sales per day, return (MAPE %, RMSE)."""
    daily = val.assign(pred=pred.clip(min=0)).groupby("date")[["sales", "pred"]].sum()
    return mape(daily["sales"], daily["pred"]), rmse(daily["sales"], daily["pred"])


def main():
    setup_mlflow()
    train, val = get_train_val()
    print(f"train rows: {len(train):,} | val rows: {len(val):,}")

    with mlflow.start_run(run_name="xgb-untuned"):
        mlflow.log_params({**PARAMS, "model": "XGBoost", "train_start": START,
                           "val_start": VAL_START, "val_end": VAL_END,
                           "n_features": len(X_COLS)})

        model = XGBRegressor(**PARAMS)
        model.fit(train[X_COLS], train["sales"])
        val_mape, val_rmse = daily_scores(val, model.predict(val[X_COLS]))
        mlflow.log_metrics({"val_mape": val_mape, "val_rmse": val_rmse})
        print(f"XGBoost -> val MAPE {val_mape:.2f}%, RMSE {val_rmse:,.0f}")
        from demand_forecast.tune import (
            update_results,  # here to avoid a circular import
        )
        update_results("XGBoost (untuned)", val_mape, val_rmse)

        imp = pd.Series(model.feature_importances_, index=X_COLS).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp.index, imp.values / imp.sum() * 100)
        ax.set_title("XGBoost feature importance (share of total gain, %)")
        ax.set_xlabel("% of total gain")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        plot_path = DOCS / "xgb_feature_importance.png"
        fig.savefig(plot_path, dpi=150)
        mlflow.log_artifact(str(plot_path))


if __name__ == "__main__":
    main()