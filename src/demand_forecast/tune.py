"""Optuna tuning for XGBoost or LightGBM. Objective = val MAPE (daily totals) on the time-based split.

Run from the repo root:
    python src/demand_forecast/tune.py --model lgbm --check          # untuned params -> should print 7.94%
    python src/demand_forecast/tune.py --model lgbm --n-trials 3     # quick test
    python src/demand_forecast/tune.py --model lgbm                  # 30 trials + MLflow log + docs/results.md
    (--model xgb is the default: untuned 6.69%, tuned 5.95%)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import mlflow.xgboost
import optuna
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast import train_lgbm  # noqa: E402
from demand_forecast.train_lgbm import (  # noqa: E402
    DOCS, START, VAL_END, VAL_START, X_COLS, setup_mlflow)
from demand_forecast.train_xgb import PARAMS, daily_scores, get_train_val  # noqa: E402

N_TRIALS = 30
SEED = 42
RESULTS = DOCS / "results.md"

# ---- XGBoost ---------------------------------------------------------------
BEST_PARAMS_PATH = ROOT / "models" / "best_params.json"
# Not tuned: same as the untuned XGBoost run
FIXED = {"tree_method": "hist", "enable_categorical": True, "random_state": SEED}
# The untuned run's values for the 5 tuned params (subsample/colsample default = 1.0).
# Used as trial 0, so the tuned result can never be worse than 6.69%.
UNTUNED = {"n_estimators": PARAMS["n_estimators"], "learning_rate": PARAMS["learning_rate"],
           "max_depth": PARAMS["max_depth"], "subsample": 1.0, "colsample_bytree": 1.0}


def xgb_space(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }


# ---- LightGBM --------------------------------------------------------------
# subsample_freq=1 so `subsample` < 1 actually turns on bagging (at 1.0 it does nothing).
FIXED_LGBM = {"random_state": SEED, "subsample_freq": 1, "verbose": -1}
# The untuned run (train_lgbm.py): 500 trees, lr 0.05, rest = LightGBM defaults. Trial 0.
UNTUNED_LGBM = {"n_estimators": train_lgbm.PARAMS["n_estimators"],
                "learning_rate": train_lgbm.PARAMS["learning_rate"],
                "num_leaves": 31, "min_child_samples": 20,
                "subsample": 1.0, "colsample_bytree": 1.0}


def lgbm_space(trial):
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }


MODELS = {
    "xgb": {"name": "XGBoost", "cls": XGBRegressor, "fixed": FIXED, "untuned": UNTUNED,
            "space": xgb_space, "expected": "6.69% / 83,403", "flavor": mlflow.xgboost,
            "params_path": BEST_PARAMS_PATH},
    "lgbm": {"name": "LightGBM", "cls": LGBMRegressor, "fixed": FIXED_LGBM,
             "untuned": UNTUNED_LGBM, "space": lgbm_space, "expected": "7.94% / 95,791",
             "flavor": mlflow.lightgbm, "params_path": ROOT / "models" / "best_params_lgbm.json"},
}


def save_best_params(params, val_mape, val_rmse, n_trials, path=BEST_PARAMS_PATH, model="xgb"):
    """Write the tuned params (plus the fixed ones and where they were picked) to JSON."""
    cfg = MODELS[model]
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "model": cfg["name"],
        "tuning": f"optuna-tpe, {n_trials} trials",
        "selected_on": {"val_start": VAL_START, "val_end": VAL_END,
                        "val_mape": round(val_mape, 4), "val_rmse": round(val_rmse, 1)},
        "params": params,   # the tuned params -> fit_score(params, ..., model=model)
        "fixed": cfg["fixed"],
    }
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved best params -> {path.relative_to(ROOT)}")


def fit_score(params, train, val, model="xgb"):
    cfg = MODELS[model]
    est = cfg["cls"](**cfg["fixed"], **params)
    est.fit(train[X_COLS], train["sales"])
    val_mape, val_rmse = daily_scores(val, est.predict(val[X_COLS]))
    return est, float(val_mape), float(val_rmse)


def make_objective(train, val, model):
    space = MODELS[model]["space"]

    def objective(trial):
        _, val_mape, val_rmse = fit_score(space(trial), train, val, model)
        trial.set_user_attr("val_rmse", val_rmse)
        return val_mape
    return objective


def plot_history(study, path, name):
    df = study.trials_dataframe()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(df["number"], df["value"], s=18, alpha=0.6, label="trial")
    ax.plot(df["number"], df["value"].cummin(), color="C1", label="best so far")
    ax.axhline(df["value"].iloc[0], ls="--", color="grey",
               label=f"untuned {df['value'].iloc[0]:.2f}%")
    ax.set_xlabel("trial")
    ax.set_ylabel("val MAPE (%)")
    ax.set_title(f"Optuna tuning: {name} val MAPE per trial")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---- docs/results.md table (between <!-- results:start --> and <!-- results:end -->) ----
def _parse_rows(block):
    rows = []
    for line in block.splitlines():
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| Model"):
            continue
        cells = [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]
        try:
            m, r = float(cells[1]), float(cells[2].replace(",", ""))
        except (IndexError, ValueError):
            m = r = None
        rows.append((cells[0], m, r))
    return rows


def render_results(rows):
    """Table with a 'vs baseline' column, best row in bold, and a one-line summary."""
    base = next(m for n, m, _ in rows if "baseline" in n)
    scored = [(n, m) for n, m, _ in rows if m is not None and "baseline" not in n]
    best_name, best_mape = min(scored, key=lambda x: x[1])
    lines = ["| Model | Val MAPE (%) | Val RMSE | vs baseline |", "|---|---|---|---|"]
    for n, m, r in rows:
        if m is None:
            cells = [n, "not run yet", "", ""]
        else:
            vs = "–" if "baseline" in n else f"{(base - m) / base * 100:.0f}% lower"
            cells = [n, f"{m:.2f}", f"{r:,.0f}", vs]
        if n == best_name:
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    lower = (base - best_mape) / base * 100
    lines += ["", f"Best: **{best_name}**, val MAPE {best_mape:.2f}%: "
                  f"{base - best_mape:.2f} points and about {lower:.0f}% lower error than "
                  f"the 28-day MA baseline ({base:.2f}%)."]
    return "\n".join(lines)


def update_results(row_name, val_mape, val_rmse, path=RESULTS):
    text = path.read_text(encoding="utf-8")
    m = re.search(r"<!-- results:start -->\n(.*?)<!-- results:end -->", text, flags=re.S)
    if not m:
        sys.exit(f"Results markers not found in {path.name}")
    rows = _parse_rows(m.group(1))
    new_row = (row_name, round(val_mape, 2), val_rmse)
    if " (Optuna" in row_name:   # replace the tuned row whatever its trial count
        prefix = row_name.split(" (Optuna")[0] + " (Optuna"
        idx = next((i for i, (n, _, _) in enumerate(rows) if n.startswith(prefix)), None)
    else:
        idx = next((i for i, (n, _, _) in enumerate(rows) if n == row_name), None)
    if idx is None:
        rows.append(new_row)
    else:
        rows[idx] = new_row
    block = render_results(rows)
    path.write_text(text[:m.start(1)] + block + "\n" + text[m.end(1):], encoding="utf-8")
    print(f"Updated {path.relative_to(ROOT)}:\n{block}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="xgb")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--check", action="store_true", help="score untuned params only")
    args = parser.parse_args()
    cfg = MODELS[args.model]
    name = cfg["name"]

    train, val = get_train_val()
    print(f"{name} | train rows: {len(train):,} | val rows: {len(val):,}")

    if args.check:
        _, m, r = fit_score(cfg["untuned"], train, val, args.model)
        print(f"Untuned {name} -> val MAPE {m:.2f}%, RMSE {r:,.0f}  (expected {cfg['expected']})")
        return

    study = optuna.create_study(study_name=f"{args.model}-demand-forecast", direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(cfg["untuned"])
    study.optimize(make_objective(train, val, args.model), n_trials=args.n_trials,
                   show_progress_bar=True)

    best = study.best_params
    print(f"\nBest trial #{study.best_trial.number}: val MAPE {study.best_value:.2f}%")
    print(f"Best params: {best}")

    model, val_mape, val_rmse = fit_score(best, train, val, args.model)
    save_best_params(best, val_mape, val_rmse, args.n_trials, cfg["params_path"], args.model)

    trials_csv = DOCS / f"optuna_{args.model}_trials.csv"
    study.trials_dataframe().to_csv(trials_csv, index=False)
    history_png = DOCS / f"optuna_{args.model}_history.png"
    plot_history(study, history_png, name)

    setup_mlflow()
    with mlflow.start_run(run_name=f"{args.model}-optuna-{args.n_trials}trials"):
        mlflow.log_params({**cfg["fixed"], **best, "model": name, "tuning": "optuna-tpe",
                           "n_trials": args.n_trials, "train_start": START,
                           "val_start": VAL_START, "val_end": VAL_END,
                           "n_features": len(X_COLS)})
        mlflow.log_metrics({"val_mape": val_mape, "val_rmse": val_rmse})
        mlflow.log_artifact(str(trials_csv))
        mlflow.log_artifact(str(history_png))
        mlflow.log_artifact(str(cfg["params_path"]))
        cfg["flavor"].log_model(model, name="model")

    print(f"\n{name} tuned -> val MAPE {val_mape:.2f}%, RMSE {val_rmse:,.0f}\n")
    update_results(f"{name} (Optuna, {args.n_trials} trials)", val_mape, val_rmse)


if __name__ == "__main__":
    main()
