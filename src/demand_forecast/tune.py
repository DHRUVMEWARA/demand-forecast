"""Optuna tuning for XGBoost. Objective = val MAPE (daily totals) on the time-based split.

Run from the repo root:
    python -m demand_forecast.tune --check          # untuned params -> should print 6.69%
    python -m demand_forecast.tune --n-trials 3     # quick test
    python -m demand_forecast.tune                  # 30 trials + MLflow log
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import optuna
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.train_lgbm import (  # noqa: E402
    DOCS, START, VAL_END, VAL_START, X_COLS, setup_mlflow)
from demand_forecast.train_xgb import PARAMS, daily_scores, get_train_val  # noqa: E402

N_TRIALS = 30
SEED = 42
BEST_PARAMS_PATH = ROOT / "models" / "best_params.json"

# Not tuned: same as the untuned XGBoost run
FIXED = {"tree_method": "hist", "enable_categorical": True, "random_state": SEED}

# The untuned run's values for the 5 tuned params (subsample/colsample default = 1.0).
# Used as trial 0, so the tuned result can never be worse than 6.69%.
UNTUNED = {"n_estimators": PARAMS["n_estimators"], "learning_rate": PARAMS["learning_rate"],
           "max_depth": PARAMS["max_depth"], "subsample": 1.0, "colsample_bytree": 1.0}


def save_best_params(params, val_mape, val_rmse, n_trials, path=BEST_PARAMS_PATH):
    """Write the tuned params (plus the fixed ones and where they were picked) to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "model": "XGBoost",
        "tuning": f"optuna-tpe, {n_trials} trials",
        "selected_on": {"val_start": VAL_START, "val_end": VAL_END,
                        "val_mape": round(val_mape, 4), "val_rmse": round(val_rmse, 1)},
        "params": params,   # the 5 tuned params -> fit_score(params, ...)
        "fixed": FIXED,
    }
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved best params -> {path.relative_to(ROOT)}")


def fit_score(params, train, val):
    model = XGBRegressor(**FIXED, **params)
    model.fit(train[X_COLS], train["sales"])
    val_mape, val_rmse = daily_scores(val, model.predict(val[X_COLS]))
    return model, float(val_mape), float(val_rmse)


def make_objective(train, val):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        _, val_mape, val_rmse = fit_score(params, train, val)
        trial.set_user_attr("val_rmse", val_rmse)
        return val_mape
    return objective


def plot_history(study, path):
    df = study.trials_dataframe()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(df["number"], df["value"], s=18, alpha=0.6, label="trial")
    ax.plot(df["number"], df["value"].cummin(), color="C1", label="best so far")
    ax.axhline(df["value"].iloc[0], ls="--", color="grey",
               label=f"untuned {df['value'].iloc[0]:.2f}%")
    ax.set_xlabel("trial")
    ax.set_ylabel("val MAPE (%)")
    ax.set_title("Optuna tuning: XGBoost val MAPE per trial")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--check", action="store_true", help="score untuned params only")
    args = parser.parse_args()

    train, val = get_train_val()
    print(f"train rows: {len(train):,} | val rows: {len(val):,}")

    if args.check:
        _, m, r = fit_score(UNTUNED, train, val)
        print(f"Untuned params -> val MAPE {m:.2f}%, RMSE {r:,.0f}  (expected 6.69% / 83,403)")
        return

    study = optuna.create_study(study_name="xgb-demand-forecast", direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(UNTUNED)
    study.optimize(make_objective(train, val), n_trials=args.n_trials, show_progress_bar=True)

    best = study.best_params
    print(f"\nBest trial #{study.best_trial.number}: val MAPE {study.best_value:.2f}%")
    print(f"Best params: {best}")

    model, val_mape, val_rmse = fit_score(best, train, val)
    save_best_params(best, val_mape, val_rmse, args.n_trials)

    trials_csv = DOCS / "optuna_xgb_trials.csv"
    study.trials_dataframe().to_csv(trials_csv, index=False)
    history_png = DOCS / "optuna_xgb_history.png"
    plot_history(study, history_png)

    setup_mlflow()
    with mlflow.start_run(run_name=f"xgb-optuna-{args.n_trials}trials"):
        mlflow.log_params({**FIXED, **best, "model": "XGBoost", "tuning": "optuna-tpe",
                           "n_trials": args.n_trials, "train_start": START,
                           "val_start": VAL_START, "val_end": VAL_END,
                           "n_features": len(X_COLS)})
        mlflow.log_metrics({"val_mape": val_mape, "val_rmse": val_rmse})
        mlflow.log_artifact(str(trials_csv))
        mlflow.log_artifact(str(history_png))
        mlflow.log_artifact(str(BEST_PARAMS_PATH))
        mlflow.xgboost.log_model(model, "model")

    print(f"\nXGBoost tuned -> val MAPE {val_mape:.2f}%, RMSE {val_rmse:,.0f}")
    print(f"Row for docs/results.md:\n| XGBoost (Optuna, {args.n_trials} trials) | "
          f"{val_mape:.2f} | {val_rmse:,.0f} |")
    print(f"\nCommit message:\nAdd Optuna tuning for XGBoost ({args.n_trials} trials); "
          f"val MAPE 6.69% -> {val_mape:.2f}%")


if __name__ == "__main__":
    main()