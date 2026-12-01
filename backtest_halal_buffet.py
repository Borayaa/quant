import os
import pandas as pd
import numpy as np
import yfinance as yf
from backtesting import Backtest
from backtest_strategies import STRATEGIES, PERIODS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SELECT_CSV = os.path.join(DATA_DIR, "select", "halal-buffet.csv")
OUT_CSV = os.path.join(BASE_DIR, "backtest_halal_buffet_results.csv")

def ensure_tickers_downloaded(tickers):
    missing = [t for t in tickers if not os.path.exists(os.path.join(DATA_DIR, f"{t}.csv"))]
    if missing:
        print(f"Downloading {len(missing)} missing tickers from halal-buffet.csv: {missing}")
        data = yf.download(
            missing,
            start="2023-01-01",
            end="2026-12-01",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        for t in missing:
            try:
                df = data.copy() if len(missing) == 1 else data[t].copy()
                df = df.dropna(how="all")
                if not df.empty and len(df) >= 5:
                    df.index.name = "Date"
                    df.to_csv(os.path.join(DATA_DIR, f"{t}.csv"))
                    print(f"  Saved {t} ({len(df)} rows)")
                else:
                    print(f"  WARNING: No data for {t}")
            except Exception as e:
                print(f"  WARNING: Failed {t}: {e}")

def main():
    select_df = pd.read_csv(SELECT_CSV)
    tickers = select_df["Ticker"].dropna().astype(str).str.strip().tolist()
    print(f"Loaded {len(tickers)} tickers from {SELECT_CSV}")

    ensure_tickers_downloaded(tickers)

    results = []
    for period_name, (start, end) in PERIODS.items():
        for ticker in tickers:
            csv_path = os.path.join(DATA_DIR, f"{ticker}.csv")
            if not os.path.exists(csv_path):
                continue
            df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
            df = df.loc[start:end].dropna()
            if len(df) < 60:
                continue

            bh_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100

            for strat_name, strat_cls in STRATEGIES.items():
                bt = Backtest(df, strat_cls, cash=100_000, commission=0.001, finalize_trades=True)
                stats = bt.run()
                results.append({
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

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_CSV, index=False)

    for period_name in PERIODS:
        sub = res_df[res_df["Period"] == period_name]
        n_tickers = sub["Ticker"].nunique()
        print(f"\n================ {period_name} ({n_tickers} tickers) ================")
        summary = sub.groupby("Strategy").agg({
            "Return [%]": "mean",
            "Buy & Hold [%]": "mean",
            "Sharpe Ratio": "mean",
            "Max Drawdown [%]": "mean",
            "Win Rate [%]": "mean",
            "Trades": "mean",
        }).sort_values("Return [%]", ascending=False)
        print(summary.round(2).to_string())

if __name__ == "__main__":
    main()
