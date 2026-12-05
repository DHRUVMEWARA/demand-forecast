"""SHAP summary plot for a tuned model (XGBoost by default, or LightGBM).

Refits the model with its saved Optuna params (models/best_params*.json) on the training data
(before 31 Jul 2017), which gives the same model as the Optuna run, then explains a sample of
validation rows with shap.TreeExplainer. Saves docs/shap_summary.png (XGBoost) or
docs/shap_summary_lgbm.png (LightGBM) and writes the top 3 features into README.md.

Run from the repo root:
    python src/demand_forecast/explain.py                # tuned XGBoost
    python src/demand_forecast/explain.py --model lgbm   # tuned LightGBM
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.features import HORIZON  # noqa: E402
from demand_forecast.train_lgbm import DOCS, X_COLS  # noqa: E402
from demand_forecast.train_xgb import get_train_val  # noqa: E402
from demand_forecast.tune import MODELS, fit_score  # noqa: E402

N_SAMPLE = 5_000
SEED = 42
README = ROOT / "README.md"
PLOTS = {"xgb": DOCS / "shap_summary.png", "lgbm": DOCS / "shap_summary_lgbm.png"}

MEANING = {
    "dayofweek": "day of the week", "month": "month", "is_payday": "payday (15th / month end)",
    "is_holiday": "national holiday", "onpromotion": "items on promotion",
    "store_nbr": "which store", "family": "which product family",
}


def meaning(f):
    """Plain-English name; lag and rolling-mean names follow features.py settings."""
    if f.startswith("lag_"):
        return f"sales {f[4:]} days ago"
    if f.startswith("roll_mean_"):
        return f"average sales over the {f[10:]} days ending {HORIZON} days ago"
    return MEANING.get(f, f)


def readme_lines(imp, name):
    top = imp.head(3)
    names = ", ".join(f"{i}. `{f}` ({meaning(f)})" for i, f in enumerate(top.index, 1))
    share = top.sum() / imp.sum() * 100
    return (f"**Top 3 features** (mean |SHAP|, tuned {name}, validation window): {names}.\n"
            f"Together they make up {share:.0f}% of the model's total SHAP impact; "
            f"`{top.index[0]}` alone moves a typical store-family forecast by about "
            f"{top.iloc[0]:,.0f} sales/day.")


def write_readme(lines, plot):
    text = README.read_text(encoding="utf-8")
    block = f"<!-- shap:start -->\n{lines}\n<!-- shap:end -->"
    if "<!-- shap:start -->" in text:
        text = re.sub(r"<!-- shap:start -->.*?<!-- shap:end -->", lambda _: block, text, flags=re.S)
    else:
        text = (text.rstrip("\n") + "\n\n## What drives the forecast (SHAP)\n" + block
                + f"\n\n![SHAP summary](docs/{plot.name})\n")
    text = re.sub(r"!\[SHAP summary\]\(docs/[^)]*\)", lambda _: f"![SHAP summary](docs/{plot.name})", text)
    README.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="xgb")
    args = parser.parse_args()
    cfg = MODELS[args.model]
    name = cfg["name"]
    plot = PLOTS[args.model]

    best = json.loads(cfg["params_path"].read_text(encoding="utf-8"))
    train, val = get_train_val()
    print(f"Refitting tuned {name} ({best['tuning']}) on {len(train):,} rows...")
    model, val_mape, _ = fit_score(best["params"], train, val, args.model)
    print(f"val MAPE {val_mape:.2f}% (expected {best['selected_on']['val_mape']:.2f}%)")

    X = val[X_COLS].sample(n=min(N_SAMPLE, len(val)), random_state=SEED)
    print(f"Computing SHAP values for {len(X):,} validation rows...")
    sv = shap.TreeExplainer(model).shap_values(X)

    # Colour categorical columns by their category code (the plot needs numbers)
    X_plot = X.copy()
    for c in X_plot.select_dtypes("category"):
        X_plot[c] = X_plot[c].cat.codes
    plt.figure()
    shap.summary_plot(sv, X_plot, show=False, max_display=len(X_COLS))
    plt.title(f"SHAP summary: tuned {name} (validation rows)")
    plt.tight_layout()
    plt.savefig(plot, dpi=150, bbox_inches="tight")
    print(f"Saved {plot.relative_to(ROOT)}")

    imp = pd.Series(np.abs(sv).mean(axis=0), index=X_COLS).sort_values(ascending=False)
    print("\nMean |SHAP| (sales/day):")
    for f, v in imp.items():
        print(f"  {f:<14} {v:>10,.1f}")

    lines = readme_lines(imp, name)
    write_readme(lines, plot)
    print(f"\nREADME.md updated:\n{lines}")


if __name__ == "__main__":
    main()
