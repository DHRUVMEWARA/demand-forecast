"""Save the tuned model's 16-day forecast so the app loads instantly (no training, no database).

Run from the repo root, after loading the data:
    python src/demand_forecast/export_forecast.py
Writes app/forecast_data.csv.gz: sales for 15 Jun - 15 Aug 2017 per store x family, with the
forecast (`pred`) filled for the validation window 31 Jul - 15 Aug 2017. Re-run after re-tuning.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_forecast.predict import CAT_COLS, forecast_window, load_best_params

OUT = ROOT / "app" / "forecast_data.csv.gz"
CHART_START = "2017-06-15"      # history shown in the app chart (also covers the 28-day baseline)
VAL_START, VAL_END = "2017-07-31", "2017-08-15"


def export_forecast(sales, holidays, params, out=OUT, val_start=VAL_START, val_end=VAL_END,
                    chart_start=CHART_START):
    val = forecast_window(sales, holidays, val_start, val_end, params)
    keys = ["date", *CAT_COLS]
    hist = sales[(sales["date"] >= chart_start) & (sales["date"] <= val_end)][[*keys, "sales"]]
    data = hist.merge(val[[*keys, "pred"]].astype({c: hist[c].dtype for c in CAT_COLS}),
                      on=keys, how="left")
    data["sales"] = data["sales"].round(2)
    data["pred"] = data["pred"].round(2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    data.sort_values(keys).to_csv(out, index=False)
    return data


def main():
    from demand_forecast.train_lgbm import load
    sales, holidays = load()
    data = export_forecast(sales, holidays, load_best_params())
    print(f"Wrote {OUT} ({len(data):,} rows, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
