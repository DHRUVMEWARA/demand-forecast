# 90-second demo script

Target length: 90 seconds (about 220 spoken words). Record the live app at
https://dhruvmewara-demand-forecast-appstreamlit-app-9xieko.streamlit.app/
(or locally with `streamlit run app/streamlit_app.py`). Windows: Win+Alt+R, or OBS.

Before recording: open the app, pick a high-volume store and family (e.g. GROCERY I),
close other tabs, set browser zoom to 110%, keep `docs/shap_summary_lgbm.png` open in a second tab.

| Time | On screen | Say |
|---|---|---|
| 0:00-0:15 **Problem** | App title "Demand Forecast: 16 days ahead" | "Stores lose money two ways: stock-outs when they under-order, and over-stock when they over-order. This project forecasts total daily sales 16 days ahead, so planners can order with confidence." |
| 0:15-0:35 **App** | Sidebar: change Store, then Product family | "This is the live Streamlit app, built on the Kaggle Store Sales data: 54 stores, 33 product families, 2013 to 2017. Pick any store and product family here." |
| 0:35-0:55 **Forecast** | Forecast chart: model vs actual vs 28-day average | "The chart compares the 16-day forecast with actual sales and the 28-day moving-average baseline. The tuned LightGBM tracks the weekly pattern closely. Very small series sell under 20 units a day, so the app warns that they are too noisy to forecast well." |
| 0:55-1:15 **SHAP** | Switch to the SHAP summary tab/image | "To see why, I used SHAP. The top three drivers are sales 28 days ago, sales 21 days ago, and the 28-day average. In plain terms: same weekday, three to four weeks back. Every feature uses data at least 16 days old, and unit tests check there is no future leakage." |
| 1:15-1:30 **Result** | README results table (LightGBM row bold) | "On the validation window the tuned LightGBM scores 7.03% MAPE against 11.40% for the baseline, 38% lower error. On a separate holdout window it scores 3.25% against 14.71%. Code, tests and CI are on GitHub." |

## Notes
- Keep the cursor slow and deliberate; pause 1 second after each click.
- Numbers come from `README.md` / `docs/results.md`; re-check them if the model is re-tuned.
- Upload to YouTube as **Unlisted**, title: "Demand Forecast: 16-day sales forecast with LightGBM + SHAP (90-sec demo)".
