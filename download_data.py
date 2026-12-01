import os
import yfinance as yf
import pandas as pd

TICKERS = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN",
    "GOOGL", "META", "TSLA", "AMD", "JPM", "BRK-B"
]

START_DATE = "2023-01-01"
END_DATE = "2026-12-01"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for ticker in TICKERS:
        print(f"Downloading {ticker} ({START_DATE} to {END_DATE})...")
        df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
        if df.empty:
            print(f"  WARNING: No data for {ticker}")
            continue
        # Flatten MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index.name = "Date"
        out_path = os.path.join(DATA_DIR, f"{ticker}.csv")
        df.to_csv(out_path)
        print(f"  Saved {len(df)} rows to {out_path} ({df.index.min().date()} -> {df.index.max().date()})")

if __name__ == "__main__":
    main()
