"""XGBoost on the same features and split as LightGBM; logged to MLflow."""
from readline import backend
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
from demand_forecast.features import FEATURE_COLS, build_features  # noqa: E402
from demand_forecast.metrics import mape, rmse  # noqa: E402
from demand_forecast.train_lgbm import (  # noqa: E402
    CAT_COLS, DOCS, START, VAL_END, VAL_START, X_COLS, load, setup_mlflow)

PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 8,
          "tree_method": "hist", "enable_categorical": True, "random_state": 42}


def main():
    setup_mlflow()
    sales, holidays = load()
    df = build_features(sales, holidays).dropna(subset=FEATURE_COLS)
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train = df[df["date"] < VAL_START]
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    print(f"train rows: {len(train):,} | val rows: {len(val):,}")

    with mlflow.start_run(run_name="xgb-untuned"):
        mlflow.log_params({**PARAMS, "model": "XGBoost", "train_start": START,
                           "val_start": VAL_START, "val_end": VAL_END,
                           "n_features": len(X_COLS)})

        model = XGBRegressor(**PARAMS)
        model.fit(train[X_COLS], train["sales"])
        val["pred"] = model.predict(val[X_COLS]).clip(min=0)

        daily = val.groupby("date")[["sales", "pred"]].sum()
        val_mape = mape(daily["sales"], daily["pred"])
        val_rmse = rmse(daily["sales"], daily["pred"])
        mlflow.log_metrics({"val_mape": val_mape, "val_rmse": val_rmse})
        print(f"XGBoost -> val MAPE {val_mape:.2f}%, RMSE {val_rmse:,.0f}")
        print(f"Row for docs/baseline_results.md:\n| XGBoost (untuned) | {val_mape:.2f} | {val_rmse:,.0f} |")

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