"""Holdout check for the Optuna-tuned XGBoost AND LightGBM.

Optuna picked its params by scoring the val window (31 Jul - 15 Aug 2017). Those are
also the last 16 days of train.csv, so no later labelled days exist. The holdout is
the 16 days just BEFORE val (15 - 30 Jul 2017): Optuna never scored on them, and every
model here is refit on data before 15 Jul only, so none of them sees holdout sales.

Run from the repo root:
    python src/demand_forecast/holdout.py --export-params   # best XGBoost Optuna run in MLflow -> models/best_params.json
    python src/demand_forecast/holdout.py                   # score both models on holdout, log to MLflow, fill docs
"""

import argparse
import json
import re
import sys
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.features import FEATURE_COLS, build_features  # noqa: E402
from demand_forecast.metrics import mape, rmse  # noqa: E402
from demand_forecast.train_lgbm import (  # noqa: E402
    CAT_COLS, DOCS, EXPERIMENT, START, VAL_END, VAL_START, X_COLS, load, setup_mlflow)
from demand_forecast.tune import (  # noqa: E402
    BEST_PARAMS_PATH, MODELS, UNTUNED, fit_score, save_best_params)

HOLDOUT_START, HOLDOUT_END = "2017-07-15", "2017-07-30"   # 16 days before val
INT_PARAMS = {"max_depth", "n_estimators"}
TUNED_KEYS = list(UNTUNED)
README = ROOT / "README.md"
RESULTS = DOCS / "results.md"
CHECK = ("xgb", "lgbm")   # models scored on the holdout


def export_params():
    """Copy the best XGBoost Optuna run's params from MLflow into models/best_params.json."""
    setup_mlflow()
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="tags.mlflow.runName LIKE 'xgb-optuna-%'",
        order_by=["metrics.val_mape ASC"], max_results=1)
    if runs.empty:
        sys.exit("No 'xgb-optuna-*' run in MLflow. Run tune.py first.")
    run = runs.iloc[0]
    params = {k: (int(float(run[f"params.{k}"])) if k in INT_PARAMS else float(run[f"params.{k}"]))
              for k in TUNED_KEYS}
    n_trials = int(run["params.n_trials"])
    print(f"MLflow run {run['run_id'][:8]} ({run['tags.mlflow.runName']}): "
          f"val MAPE {run['metrics.val_mape']:.2f}%")
    save_best_params(params, run["metrics.val_mape"], run["metrics.val_rmse"], n_trials)


def ma28_scores(sales):
    """Flat 28-day moving average of daily totals, made just before the holdout starts."""
    daily = sales.groupby("date")["sales"].sum().asfreq("D")
    hist = daily.loc[:pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=1)].dropna().tail(28)
    actual = daily.loc[HOLDOUT_START:HOLDOUT_END]
    pred = pd.Series(hist.mean(), index=actual.index)
    return mape(actual, pred), rmse(actual, pred)


def fill_marker(path, block):
    """Replace the text between <!-- holdout:start --> and <!-- holdout:end -->."""
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(r"(<!-- holdout:start -->\n).*?(<!-- holdout:end -->)",
                     lambda m: m.group(1) + block + "\n" + m.group(2), text, flags=re.S)
    if n != 1:
        sys.exit(f"Holdout markers not found in {path.name}")
    path.write_text(new, encoding="utf-8")


def verdict(name, tu_mape, un_mape, val_mape):
    """One line: does tuning still help on days Optuna never scored?"""
    if abs(tu_mape - un_mape) < 0.05:
        return (f"{name}: tuned and untuned score about the same on the holdout "
                f"({tu_mape:.2f}% vs {un_mape:.2f}%), so the gain on val ({val_mape:.2f}%) "
                f"does not clearly carry over.")
    if tu_mape < un_mape:
        return (f"{name}: tuning holds up on days Optuna never scored: {tu_mape:.2f}% vs "
                f"{un_mape:.2f}% untuned (val: {val_mape:.2f}%).")
    return (f"{name}: tuning does not carry over: tuned {tu_mape:.2f}% vs {un_mape:.2f}% "
            f"untuned on the holdout, so part of the {val_mape:.2f}% val score is fitted "
            f"to the val window.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-params", action="store_true",
                        help="write models/best_params.json from the best MLflow XGBoost Optuna run")
    args = parser.parse_args()
    if args.export_params:
        export_params()
        return

    best = {}
    for key in CHECK:
        path = MODELS[key]["params_path"]
        if not path.exists():
            sys.exit(f"{path.relative_to(ROOT)} missing. Run tune.py --model {key} first.")
        best[key] = json.loads(path.read_text(encoding="utf-8"))

    sales, holidays = load()
    df = build_features(sales, holidays).dropna(subset=FEATURE_COLS)
    for c in CAT_COLS:
        df[c] = df[c].astype("category")
    train = df[df["date"] < HOLDOUT_START]
    hold = df[(df["date"] >= HOLDOUT_START) & (df["date"] <= HOLDOUT_END)].copy()
    assert hold["date"].nunique() == 16, hold["date"].nunique()
    assert hold["date"].max() < pd.Timestamp(VAL_START)
    print(f"train rows: {len(train):,} (to {train['date'].max().date()}) | "
          f"holdout rows: {len(hold):,} ({HOLDOUT_START} to {HOLDOUT_END})")

    ma_mape, ma_rmse = ma28_scores(sales)
    rows = [("28-day moving average", ma_mape, ma_rmse)]
    verdicts, tuned_scores = [], {}

    setup_mlflow()
    for key in CHECK:
        cfg, info = MODELS[key], best[key]
        name, tuned = cfg["name"], info["params"]
        val_mape = info["selected_on"]["val_mape"]

        _, un_mape, un_rmse = fit_score(cfg["untuned"], train, hold, key)
        model, tu_mape, tu_rmse = fit_score(tuned, train, hold, key)
        rows += [(f"{name} (untuned)", un_mape, un_rmse),
                 (f"{name} (Optuna-tuned)", tu_mape, tu_rmse)]
        verdicts.append(verdict(name, tu_mape, un_mape, val_mape))
        tuned_scores[name] = (tu_mape, un_mape)

        with mlflow.start_run(run_name=f"{key}-tuned-holdout"):
            mlflow.log_params({**cfg["fixed"], **tuned, "model": name, "tuning": info["tuning"],
                               "train_start": START, "train_end_excl": HOLDOUT_START,
                               "holdout_start": HOLDOUT_START, "holdout_end": HOLDOUT_END,
                               "params_selected_on": f"{VAL_START}..{VAL_END}",
                               "n_features": len(X_COLS)})
            mlflow.log_metrics({"holdout_mape": tu_mape, "holdout_rmse": tu_rmse,
                                "holdout_mape_untuned": un_mape, "holdout_rmse_untuned": un_rmse,
                                "holdout_mape_ma28": ma_mape, "holdout_rmse_ma28": ma_rmse,
                                "val_mape": val_mape})
            mlflow.log_artifact(str(cfg["params_path"]))
            cfg["flavor"].log_model(model, name="model")

    for n, m, r in rows:
        print(f"{n:<26} holdout MAPE {m:5.2f}%  RMSE {r:,.0f}")
    print()
    for v in verdicts:
        print(v)

    table = "\n".join(["| Model | Holdout MAPE (%) | Holdout RMSE |", "|---|---|---|"]
                      + [f"| {n} | {m:.2f} | {r:,.0f} |" for n, m, r in rows])
    fill_marker(RESULTS, table + "\n\n" + "\n\n".join(verdicts))

    # The old note said only XGBoost was checked; both are checked now.
    text = RESULTS.read_text(encoding="utf-8")
    RESULTS.write_text(text.replace("So far the holdout covers XGBoost only.\n",
                                    "The holdout covers XGBoost and LightGBM.\n"), encoding="utf-8")

    parts = [f"tuned {n} **{t:.2f}%** (untuned {u:.2f}%)" for n, (t, u) in tuned_scores.items()]
    fill_marker(README, "**Holdout check** (15–30 Jul 2017, never scored by Optuna): "
                        + ", ".join(parts) + f", 28-day MA {ma_mape:.2f}%. "
                        "Details: [docs/results.md](docs/results.md)")
    print(f"\nUpdated {RESULTS.relative_to(ROOT)} and README.md")


if __name__ == "__main__":
    main()
