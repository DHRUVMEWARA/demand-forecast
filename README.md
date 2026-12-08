# Demand Forecast
![Demo GIF](docs/demo.gif)
[![CI](https://github.com/DHRUVMEWARA/demand-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/DHRUVMEWARA/demand-forecast/actions/workflows/ci.yml)

**Problem:** Forecast total daily sales 16 days ahead to cut stock-outs and over-stock.

**Live demo:** [https://dhruvmewara-demand-forecast-appstreamlit-app-9xieko.streamlit.app/](https://dhruvmewara-demand-forecast-appstreamlit-app-9xieko.streamlit.app/) (pick a store and product family; compare the forecast with actual sales)

![Demo app](docs/app_screenshot.png)

## Summary
- **Result:** a tuned LightGBM forecasts total daily sales 16 days ahead with **7.03% MAPE** on the validation window, against 11.40% for a 28-day moving average (38% lower error). On a separate holdout window never seen by the tuner it scores 3.25% vs 14.71% for the baseline.
- **What drives it:** sales from the same weekday 3 to 4 weeks earlier (`lag_28`, `lag_21`) and the 28-day average (`roll_mean_28`). Every feature uses data at least 16 days old, and unit tests check there is no future leakage.
- **Engineering:** feature code and tests, Optuna tuning with MLflow tracking, SHAP explanations, CI (ruff + pytest), and a Streamlit demo app.
- **Limits:** the model is built for the all-stores total. A single store and family that sells under about 20 units a day is too noisy to forecast well (the app warns about this), and the validation window is only 16 days.
- **Next steps:** forecast small series at a higher level (family across stores), add oil price and store features, and validate on several windows with rolling-origin backtests.

## Data source
- **Main:** Kaggle "Store Sales - Time Series Forecasting" (public, so anyone can rerun the project)
  - Daily sales by store and product family, 2013-2017, plus promotions, oil prices, holidays and store info
- **Optional:** anonymised family-business sales data, used with permission. It stays private and is never uploaded to GitHub.

## Get the data
1. Join the competition on Kaggle and accept the rules
2. Save your Kaggle API token in `~/.kaggle/access_token`
3. Download:
   kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
4. Load into SQLite:
   python src/demand_forecast/load_data.py

**train.csv:** 3,000,888 rows, 2013-01-01 to 2017-08-15 (54 stores × 33 product families)
## Setup
pip install -r requirements.txt

## Reproduce the results
Run from the repo root, after loading the data (see "Get the data"):

    python src/demand_forecast/train_lgbm.py                # untuned LightGBM, logs to MLflow
    python src/demand_forecast/tune.py --model lgbm         # 30 Optuna trials, updates docs/results.md
    python src/demand_forecast/holdout.py                   # holdout check
    python src/demand_forecast/explain.py --model lgbm      # SHAP
    python -m pytest -q                                     # unit tests

## Demo app
    streamlit run app/streamlit_app.py

Loads the saved forecast `app/forecast_data.csv.gz` (instant start). Create or refresh it with `python src/demand_forecast/export_forecast.py` after re-tuning. Without it, the app trains the tuned LightGBM from `data/store_sales.db`, or from the small sample `app/sample_store_sales.db` (`python src/demand_forecast/make_sample.py`). Then pick a store and product family to compare the 16-day forecast with actual sales and the 28-day average baseline.

## Status
- [x] Repo skeleton
- [x] Problem statement and data source
- [x] Download and explore the data
- [x] Baseline forecast
- [x] ML model and evaluation
- [x] Download the data (explore next)
- [x] Continuous integration (ruff + pytest)
- [x] Demo app (Streamlit)
## EDA findings
**Demo:** [90-sec video walkthrough](https://youtu.be/Kw7Wg6Mdpgs) · [script](docs/demo_script.md)


![Daily sales trend](docs/daily_sales_trend.png)

1. **Sales are growing.** Average daily sales more than doubled, from ~386K in 2013 to ~856K in 2017 (+122%; 2017 data runs to mid-August). Sales drop to near zero every 1 January, when stores are closed.
2. **A few families drive the business.** GROCERY I, BEVERAGES and PRODUCE make up 64% of all sales, so forecast accuracy on these matters most.
3. **Holidays and promotions lift sales.** National holidays average +19% above normal days, and store-family-days on promotion sell 619% more than those without. Part of the promo effect comes from promotions being used more on big families, so the model needs both features rather than taking this number at face value.

![Top 10 families](docs/top10_families.png)
![Holidays and promotions vs sales](docs/holiday_promo_vs_sales.png)

## Results
Total daily sales, validation 31 Jul – 15 Aug 2017 (16 days). Tracked in MLflow.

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

<!-- holdout:start -->
**Holdout check** (15–30 Jul 2017, never scored by Optuna): tuned XGBoost **3.89%** (untuned 3.84%), tuned LightGBM **3.25%** (untuned 3.88%), 28-day MA 14.71%. Details: [docs/results.md](docs/results.md)
<!-- holdout:end -->

Full table and plots: [docs/results.md](docs/results.md) · Best params: [models/best_params_lgbm.json](models/best_params_lgbm.json)

![Feature importance](docs/lgbm_feature_importance.png)

## What drives the forecast (SHAP)
<!-- shap:start -->
**Top 3 features** (mean |SHAP|, tuned LightGBM, validation window): 1. `lag_28` (sales 28 days ago), 2. `lag_21` (sales 21 days ago), 3. `roll_mean_28` (average sales over the 28 days ending 16 days ago).
Together they make up 49% of the model's total SHAP impact; `lag_28` alone moves a typical store-family forecast by about 142 sales/day.
<!-- shap:end -->

![SHAP summary](docs/shap_summary_lgbm.png)

## Business recommendations
The top SHAP features show the model leans on sales from the same weekday in earlier weeks, so planning can lean on those patterns too.

1. **Plan stock around the same weekday 3 to 4 weeks back (`lag_28`, `lag_21`).** Sales 28 and 21 days ago are the strongest signals. Set weekly replenishment from what sold on the matching weekday 3 to 4 weeks earlier, and review order sizes on a 4-week cycle.
2. **Use the 28-day average as the base order level (`roll_mean_28`).** The recent 28-day average sets the baseline demand. Adjust it for known events, such as holidays and promotions, instead of rebuilding the forecast each time.
3. **Watch the 3-4 week window for early warning.** A sharp drop or spike in sales 21 to 28 days ago will flow into the forecast 16 days out, so flag unusual days in that window early and fix the data or reorder before they distort the plan.
