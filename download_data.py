import os
import io
import time
import urllib.request
import yfinance as yf
import pandas as pd

START_DATE = "2023-01-01"
END_DATE = "2026-12-01"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MAX_BYTES = 200 * 1024 * 1024 * 1024  # 200 GB limit
BATCH_SIZE = 100

def get_dir_size(path):
    total = 0
    for entry in os.scandir(path):
        if entry.is_file():
            total += entry.stat().st_size
    return total

def fetch_all_us_tickers():
    tickers = set()
    urls = [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", "Symbol"),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "ACT Symbol"),
    ]
    for url, col in urls:
        print(f"Fetching ticker list from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(text), sep="|")
        if "Test Issue" in df.columns:
            df = df[df["Test Issue"] == "N"]
        for sym in df[col].dropna().astype(str):
            sym = sym.strip()
            # Skip file creation time footer or invalid symbols with spaces/special chars
            if not sym or " " in sym or "$" in sym or sym.startswith("File Creation"):
                continue
            # yfinance uses '-' instead of '.' for class shares like BRK.B -> BRK-B
            sym = sym.replace(".", "-")
            tickers.add(sym)
    return sorted(tickers)

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    all_tickers = fetch_all_us_tickers()
    print(f"Total US-listed tickers found: {len(all_tickers)}")

    # Skip already downloaded tickers
    existing = {os.path.splitext(f)[0] for f in os.listdir(DATA_DIR) if f.endswith(".csv")}
    to_download = [t for t in all_tickers if t not in existing]
    print(f"Already downloaded: {len(existing)} | Remaining: {len(to_download)}")

    saved_count = 0
    for i in range(0, len(to_download), BATCH_SIZE):
        if get_dir_size(DATA_DIR) >= MAX_BYTES:
            print("Reached 200 GB disk space limit. Stopping.")
            break

        batch = to_download[i : i + BATCH_SIZE]
        print(f"\nBatch {i // BATCH_SIZE + 1}/{(len(to_download) + BATCH_SIZE - 1) // BATCH_SIZE}: downloading {len(batch)} tickers...")
        try:
            data = yf.download(
                batch,
                start=START_DATE,
                end=END_DATE,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"  Batch error: {e}")
            time.sleep(2)
            continue

        if data.empty:
            continue

        for ticker in batch:
            try:
                if len(batch) == 1:
                    df = data.copy()
                else:
                    if ticker not in data.columns.get_level_values(0):
                        continue
                    df = data[ticker].copy()
                df = df.dropna(how="all")
                if df.empty or len(df) < 5:
                    continue
                df.index.name = "Date"
                out_path = os.path.join(DATA_DIR, f"{ticker}.csv")
                df.to_csv(out_path)
                saved_count += 1
            except Exception:
                continue

        size_mb = get_dir_size(DATA_DIR) / (1024 * 1024)
        print(f"  Saved so far this run: {saved_count} | Total data size: {size_mb:.2f} MB")

    total_files = len([f for f in os.listdir(DATA_DIR) if f.endswith(".csv")])
    size_mb = get_dir_size(DATA_DIR) / (1024 * 1024)
    print(f"\nDone! Total CSV files in {DATA_DIR}: {total_files} ({size_mb:.2f} MB)")

if __name__ == "__main__":
    main()
