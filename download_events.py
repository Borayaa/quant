import os
import urllib.request
import pandas as pd

EVENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "events")
FRED_SERIES = {
    "VIXCLS": "VIX Volatility Index",
    "DGS10": "10-Year Treasury Yield",
    "DGS2": "2-Year Treasury Yield",
    "FEDFUNDS": "Federal Funds Rate",
    "CPIAUCSL": "Consumer Price Index (CPI)",
    "UNRATE": "Unemployment Rate",
}

def main():
    os.makedirs(EVENTS_DIR, exist_ok=True)
    frames = {}
    for series_id, desc in FRED_SERIES.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        print(f"Downloading {series_id} ({desc})...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            df = pd.read_csv(resp)
        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.set_index(date_col).loc["2022-01-01":"2026-12-01"]
        df.columns = [series_id]
        frames[series_id] = df[series_id]
        out_path = os.path.join(EVENTS_DIR, f"{series_id}.csv")
        df.to_csv(out_path)
        print(f"  Saved {len(df)} rows to {out_path}")

    # Combine into a single daily forward-filled macro events table
    macro = pd.DataFrame(frames).sort_index().ffill()
    macro["YIELD_SPREAD_10Y_2Y"] = macro["DGS10"] - macro["DGS2"]
    macro["FED_HIKE_PAUSE"] = macro["FEDFUNDS"].diff(63) <= 0  # True when Fed is pausing/cutting
    macro_path = os.path.join(EVENTS_DIR, "macro_events_daily.csv")
    macro.to_csv(macro_path)
    print(f"\nSaved combined daily macro events ({len(macro)} rows) to {macro_path}")

if __name__ == "__main__":
    main()
