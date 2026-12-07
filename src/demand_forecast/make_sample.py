"""Export a small sample database so the app can run without the full Kaggle data (e.g. on Streamlit Cloud).

Run from the repo root, after loading the data:
    python src/demand_forecast/make_sample.py
Writes app/sample_store_sales.db (a few stores, all families, 2016 onwards; a few MB).
"""
import argparse
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "store_sales.db"
OUT = ROOT / "app" / "sample_store_sales.db"
STORES = [1, 3, 8, 9, 24, 44, 45, 47]
FROM = "2016-01-01"


def make_sample(src, out, stores, start=FROM):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    marks = ",".join("?" * len(stores))
    with sqlite3.connect(out) as con:
        con.execute("ATTACH DATABASE ? AS src", (str(src),))
        con.execute(
            "CREATE TABLE train AS SELECT date, store_nbr, family, sales, onpromotion "
            f"FROM src.train WHERE date >= ? AND store_nbr IN ({marks})", [start, *stores])
        con.execute("CREATE TABLE holidays_events AS SELECT * FROM src.holidays_events")
        n = con.execute("SELECT COUNT(*) FROM train").fetchone()[0]
        con.commit()
        con.execute("DETACH DATABASE src")
    with sqlite3.connect(out) as con:
        con.execute("VACUUM")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", type=int, nargs="+", default=STORES)
    args = ap.parse_args()
    if not SRC.exists():
        raise SystemExit(f"{SRC} not found. Load the data first (see README).")
    n = make_sample(SRC, OUT, args.stores)
    print(f"Wrote {OUT} ({n:,} rows, {OUT.stat().st_size / 1e6:.1f} MB), stores {args.stores}")


if __name__ == "__main__":
    main()
