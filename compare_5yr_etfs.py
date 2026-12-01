import os
import numpy as np
import pandas as pd
import yfinance as yf
from research_loop import calc_metrics
from research_iterations_2_4 import backtest_weights
from research_geometric_manifold import build_geometric_manifold_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SELECT_CSV = os.path.join(BASE_DIR, "data", "select", "halal-buffet.csv")
START = "2021-12-01"
END = "2026-12-01"

def main():
    meta = pd.read_csv(SELECT_CSV)
    meta["Ticker"] = meta["Ticker"].astype(str).str.strip()
    tickers = meta["Ticker"].tolist()
    benchmarks = ["SPY", "SPUS", "HLAL"]

    print(f"Downloading 5-year data ({START} to {END}) for {len(tickers)} halal-buffet stocks + {benchmarks}...")
    all_syms = tickers + benchmarks
    data = yf.download(all_syms, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Separate halal-buffet stocks and benchmarks
    avail_halal = [t for t in tickers if t in data.columns and data[t].dropna().shape[0] > 200]
    halal_prices = data[avail_halal].sort_index().ffill().bfill()

    # Market-cap weights (S&P 500 style)
    mcap = meta.set_index("Ticker").loc[avail_halal, "Market Cap ($B)"].astype(float)
    w_mcap = mcap / mcap.sum()
    w_mcap_df = pd.DataFrame(
        np.tile(w_mcap.values, (len(halal_prices), 1)),
        index=halal_prices.index,
        columns=halal_prices.columns,
    )

    # Equal-weight
    w_eq_df = pd.DataFrame(1.0 / len(avail_halal), index=halal_prices.index, columns=halal_prices.columns)

    # Geometric Manifold (Monthly)
    w_geo_df = build_geometric_manifold_weights(halal_prices, lookback=60, n_components=3, z_thresh=1.5, freq="ME")

    rows = []
    for name, w_df in [
        ("Halal-Buffet (Market-Cap Weighted, S&P500-style)", w_mcap_df),
        ("Halal-Buffet (Equal-Weight)", w_eq_df),
        ("Halal-Buffet (Geometric Manifold Monthly)", w_geo_df),
    ]:
        eq = backtest_weights(halal_prices, w_df, fee_bps=0.0 if "Geometric" not in name else 10.0)
        m = calc_metrics(eq)
        m["Portfolio / ETF"] = name
        rows.append(m)

    for b in benchmarks:
        s = data[b].dropna().loc[halal_prices.index.min():halal_prices.index.max()]
        eq = (s / s.iloc[0]) * 100_000.0
        m = calc_metrics(eq)
        m["Portfolio / ETF"] = b
        rows.append(m)

    res = pd.DataFrame(rows).sort_values("Total Return [%]", ascending=False)
    res.to_csv(os.path.join(BASE_DIR, "compare_5yr_etfs.csv"), index=False)
    print(f"\n================ 5-Year Comparison ({halal_prices.index.min().date()} -> {halal_prices.index.max().date()}) ================")
    print(res[["Portfolio / ETF", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
