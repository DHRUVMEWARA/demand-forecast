# Results

Target: total daily sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days, the last 16 days of `train.csv`).
All models use the same features and split; runs are tracked in MLflow (experiment `demand-forecast`).

| Model | Val MAPE (%) | Val RMSE |
|---|---|---|
| 28-day moving average (baseline) | 11.40 | 109,559 |
| LightGBM (untuned) | 7.94 | 95,791 |
| XGBoost (untuned, max_depth 8) | 6.69 | 83,403 |
| **XGBoost (Optuna, 30 trials)** | **5.95** | **77,672** |

Tuned XGBoost cuts MAPE from 11.40% to 5.95%: 5.45 points, about 48% lower error than the baseline.
For reference, a lag-7 forecast (same weekday last week) scores 14.31% / 148,439.

Best params: [`models/best_params.json`](../models/best_params.json)

## Holdout check

Optuna picked its params by scoring the val window, so 5.95% may be a little optimistic.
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

![Optuna tuning history](optuna_xgb_history.png)

![Baselines](baseline_ma28.png)

![LightGBM feature importance](lgbm_feature_importance.png)

![XGBoost feature importance](xgb_feature_importance.png)
