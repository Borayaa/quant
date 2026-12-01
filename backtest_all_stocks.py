import os
import glob
import pandas as pd
import numpy as np
from multiprocessing import Pool, cpu_count
from backtesting import Backtest
from backtest_strategies import STRATEGIES, PERIODS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_CSV = os.path.join(BASE_DIR, "backtest_all_results.csv")

def process_ticker(csv_path):
    ticker = os.path.splitext(os.path.basename(csv_path))[0]
    try:
        df_full = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
    except Exception:
        return []

    rows = []
    for period_name, (start, end) in PERIODS.items():
        try:
            df = df_full.loc[start:end].dropna()
            if len(df) < 60 or (df["Close"] <= 0).any():
                continue
            bh_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
            for strat_name, strat_cls in STRATEGIES.items():
                bt = Backtest(df, strat_cls, cash=100_000, commission=0.001, finalize_trades=True)
                stats = bt.run()
                rows.append({
                    "Period": period_name,
                    "Ticker": ticker,
                    "Strategy": strat_name,
                    "Return [%]": stats["Return [%]"],
                    "Buy & Hold [%]": bh_ret,
                    "Sharpe Ratio": stats["Sharpe Ratio"] if pd.notna(stats["Sharpe Ratio"]) else 0.0,
                    "Max Drawdown [%]": stats["Max. Drawdown [%]"],
                    "Win Rate [%]": stats["Win Rate [%]"] if pd.notna(stats["Win Rate [%]"]) else 0.0,
                    "Trades": stats["# Trades"],
                })
        except Exception:
            continue
    return rows

def main():
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    print(f"Found {len(csv_files)} CSV files in {DATA_DIR}. Running with {cpu_count()} workers...")

    all_rows = []
    with Pool(processes=cpu_count()) as pool:
        for i, res in enumerate(pool.imap_unordered(process_ticker, csv_files, chunksize=50), 1):
            all_rows.extend(res)
            if i % 1000 == 0 or i == len(csv_files):
                print(f"Processed {i}/{len(csv_files)} tickers ({len(all_rows)} backtest rows)...")

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(res_df)} rows to {OUT_CSV}")

    for period_name in PERIODS:
        sub = res_df[res_df["Period"] == period_name]
        n_tickers = sub["Ticker"].nunique()
        print(f"\n================ {period_name} ({n_tickers} tickers) [MEAN] ================")
        summary_mean = sub.groupby("Strategy").agg({
            "Return [%]": "mean",
            "Buy & Hold [%]": "mean",
            "Sharpe Ratio": "mean",
            "Max Drawdown [%]": "mean",
            "Win Rate [%]": "mean",
            "Trades": "mean",
        }).sort_values("Return [%]", ascending=False)
        print(summary_mean.round(2).to_string())

        print(f"\n================ {period_name} ({n_tickers} tickers) [MEDIAN] ================")
        summary_med = sub.groupby("Strategy").agg({
            "Return [%]": "median",
            "Buy & Hold [%]": "median",
            "Sharpe Ratio": "median",
            "Max Drawdown [%]": "median",
            "Win Rate [%]": "median",
            "Trades": "median",
        }).sort_values("Return [%]", ascending=False)
        print(summary_med.round(2).to_string())

if __name__ == "__main__":
    main()
