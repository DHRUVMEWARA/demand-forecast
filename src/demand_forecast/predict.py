"""Fit the tuned LightGBM on data before a cutoff and forecast the next 16 days (used by the app)."""
import json
import sys
from pathlib import Path

from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.features import FEATURE_COLS, build_features

CAT_COLS = ["store_nbr", "family"]
X_COLS = FEATURE_COLS + CAT_COLS
BEST_PARAMS_PATH = ROOT / "models" / "best_params_lgbm.json"


def load_best_params(path=BEST_PARAMS_PATH):
    """Tuned params plus the fixed ones, as saved by tune.py --model lgbm."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    return {**saved["params"], **saved["fixed"]}


def forecast_window(sales, holidays, val_start, val_end, params):
    """Train on rows before val_start; return val rows with columns date, store_nbr, family, sales, pred."""
    df = build_features(sales, holidays).dropna(subset=FEATURE_COLS)
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train = df[df["date"] < val_start]
    val = df[(df["date"] >= val_start) & (df["date"] <= val_end)].copy()
    if train.empty or val.empty:
        raise ValueError("No rows in the train or validation window")

    model = LGBMRegressor(**params)
    model.fit(train[X_COLS], train["sales"])
    val["pred"] = model.predict(val[X_COLS]).clip(min=0)
    for c in CAT_COLS:
        val[c] = val[c].astype(train[c].dtype.categories.dtype)
    return val[["date", *CAT_COLS, "sales", "pred"]]
