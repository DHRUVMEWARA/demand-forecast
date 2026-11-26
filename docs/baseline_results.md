# Baseline results

Daily total sales, all stores. Validation: 31 Jul – 15 Aug 2017 (16 days).

| Model | Val MAPE (%) | Val RMSE |
|---|---|---|
| 28-day moving average | 11.40 | 109,559 |
| Lag-7 (same weekday last week) | 14.31 | 148,439 |

Best baseline: **28-day moving average**. This is the score later models must beat.

![Baselines](baseline_ma28.png)