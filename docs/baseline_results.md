# Baseline results

Daily total sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days).

| Model | Val MAPE (%) | Val RMSE |
|---|---|---|
| 28-day moving average | 11.40 | 109,559 |
| Lag-7 (same weekday last week) | 14.31 | 148,439 |

Best baseline: **28-day moving average**. This is the score later models must beat.

![Baselines](baseline_ma28.png)

# Results

Daily total sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days).

| Model | Val MAPE (%) | Val RMSE |
|---|---|---|
| 28-day moving average | 11.40 | 109,559 |
| Lag-7 (same weekday last week) | 14.31 | 148,439 |
| LightGBM (untuned) | 7.94 | 95,791 |
| XGBoost (untuned) | <xgb mape> | <xgb rmse> |

Best so far: **<LightGBM or XGBoost>**, <x.xx> pts better than the 28-day MA baseline (11.40%).
Both models use the same features and validation split; runs are tracked in MLflow (experiment `demand-forecast`).

![Baselines](baseline_ma28.png)

![LightGBM feature importance](lgbm_feature_importance.png)

![XGBoost feature importance](xgb_feature_importance.png)

# Results

Daily total sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days).

| Model | Val MAPE (%) | Val RMSE |
|---|---|---|
| 28-day moving average | 11.40 | 109,559 |
| Lag-7 (same weekday last week) | 14.31 | 148,439 |
| LightGBM (untuned) | 7.94 | 95,791 |
| XGBoost (untuned, max_depth 8) | 6.69 | 83,403 |

Best so far: **XGBoost (untuned)**, 4.71 pts better than the 28-day MA baseline (about 41% lower error).
Both models use the same features and validation split; runs are tracked in MLflow (experiment `demand-forecast`).

Note: both models are untuned. XGBoost used deeper trees (max_depth 8) than LightGBM's defaults, so the gap may shrink after tuning.

![Baselines](baseline_ma28.png)

![LightGBM feature importance](lgbm_feature_importance.png)

![XGBoost feature importance](xgb_feature_importance.png)