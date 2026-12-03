# Results

Target: total daily sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days, the last 16 days of `train.csv`).
All models use the same features and split; runs are tracked in MLflow (experiment `demand-forecast`).

<!-- results:start -->
| Model | Val MAPE (%) | Val RMSE | vs baseline |
|---|---|---|---|
| 28-day moving average (baseline) | 11.40 | 109,559 | – |
| LightGBM (untuned) | 7.94 | 95,791 | 30% lower |
| XGBoost (untuned) | 6.69 | 83,403 | 41% lower |
| **XGBoost (Optuna, 30 trials)** | **5.95** | **77,672** | **48% lower** |
| LightGBM (Optuna, 30 trials) | 6.02 | 76,344 | 47% lower |

Best: **XGBoost (Optuna, 30 trials)**, val MAPE 5.95%: 5.45 points and about 48% lower error than the 28-day MA baseline (11.40%).
<!-- results:end -->

For reference, a lag-7 forecast (same weekday last week) scores 14.31% / 148,439.

Best params: XGBoost [`models/best_params.json`](../models/best_params.json) · LightGBM [`models/best_params_lgbm.json`](../models/best_params_lgbm.json)

Tuning: `python src/demand_forecast/tune.py --model xgb` or `--model lgbm` (30 Optuna trials each, objective = val MAPE).

## Holdout check

Optuna picked its params by scoring the val window, so tuned val scores may be a little optimistic.
So far the holdout covers XGBoost only.
The val window is already the end of the data, so the holdout is the 16 days just before it
(15 – 30 Jul 2017). Optuna never scored on these days. Every model is refit on data before
15 Jul. Run: `python src/demand_forecast/holdout.py`

<!-- holdout:start -->
| Model | Holdout MAPE (%) | Holdout RMSE |
|---|---|---|
| 28-day moving average | 14.71 | 146,450 |
| XGBoost (untuned) | 3.95 | 43,231 |
| XGBoost (Optuna-tuned) | 4.03 | 44,721 |

Tuning does not carry over: tuned 4.03% vs 3.95% untuned on the holdout, so part of the 5.95% val score is fitted to the val window.
<!-- holdout:end -->

![Optuna tuning history: XGBoost](optuna_xgb_history.png)

![Optuna tuning history: LightGBM](optuna_lgbm_history.png)

![Baselines](baseline_ma28.png)

![LightGBM feature importance](lgbm_feature_importance.png)

![XGBoost feature importance](xgb_feature_importance.png)
