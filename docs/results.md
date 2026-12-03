# Results

Target: total daily sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days, the last 16 days of `train.csv`).
All models use the same features and split; runs are tracked in MLflow (experiment `demand-forecast`).

<!-- results:start -->
| Model | Val MAPE (%) | Val RMSE | vs baseline |
|---|---|---|---|
| 28-day moving average (baseline) | 11.40 | 109,559 | – |
| LightGBM (untuned) | 7.79 | 95,099 | 32% lower |
| XGBoost (untuned) | 7.59 | 89,164 | 33% lower |
| XGBoost (Optuna, 30 trials) | 7.48 | 90,801 | 34% lower |
| **LightGBM (Optuna, 30 trials)** | **7.03** | **79,484** | **38% lower** |

Best: **LightGBM (Optuna, 30 trials)**, val MAPE 7.03%: 4.37 points and about 38% lower error than the 28-day MA baseline (11.40%).
<!-- results:end -->

For reference, a lag-7 forecast (same weekday last week) scores 14.31% / 148,439.

Best params: XGBoost [`models/best_params.json`](../models/best_params.json) · LightGBM [`models/best_params_lgbm.json`](../models/best_params_lgbm.json)

Tuning: `python src/demand_forecast/tune.py --model xgb` or `--model lgbm` (30 Optuna trials each, objective = val MAPE).

## Holdout check

Optuna picked its params by scoring the val window, so tuned val scores may be a little optimistic.
The holdout covers XGBoost and LightGBM.
The val window is already the end of the data, so the holdout is the 16 days just before it
(15 – 30 Jul 2017). Optuna never scored on these days. Every model is refit on data before
15 Jul. Run: `python src/demand_forecast/holdout.py`

<!-- holdout:start -->
| Model | Holdout MAPE (%) | Holdout RMSE |
|---|---|---|
| 28-day moving average | 14.71 | 146,450 |
| XGBoost (untuned) | 3.84 | 40,781 |
| XGBoost (Optuna-tuned) | 3.89 | 40,727 |
| LightGBM (untuned) | 3.88 | 41,910 |
| LightGBM (Optuna-tuned) | 3.25 | 37,800 |

XGBoost: tuned and untuned score about the same on the holdout (3.89% vs 3.84%), so the gain on val (7.48%) does not clearly carry over.

LightGBM: tuning holds up on days Optuna never scored: 3.25% vs 3.88% untuned (val: 7.03%).
<!-- holdout:end -->

![Optuna tuning history: XGBoost](optuna_xgb_history.png)

![Optuna tuning history: LightGBM](optuna_lgbm_history.png)

![Baselines](baseline_ma28.png)

![LightGBM feature importance](lgbm_feature_importance.png)

![XGBoost feature importance](xgb_feature_importance.png)
