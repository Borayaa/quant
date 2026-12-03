import os
import numpy as np
import pandas as pd
import yfinance as yf
import timesfm
from research_loop import calc_metrics
from research_iterations_2_4 import backtest_weights
from research_geometric_manifold import build_geometric_manifold_weights
from optimize_timesfm3 import run_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SELECT_CSV = os.path.join(BASE_DIR, "data", "select", "halal-buffet.csv")

def main():
    meta = pd.read_csv(SELECT_CSV)
    meta["Ticker"] = meta["Ticker"].astype(str).str.strip()
    tickers = meta["Ticker"].tolist()
    benchmarks = ["SPY", "SPUS", "HLAL"]

    print("Downloading 5-year data (2021-09-01 to 2026-12-01 for 64-day warmup)...")
    data = yf.download(tickers + benchmarks, start="2021-09-01", end="2026-12-01", auto_adjust=True, progress=False)["Close"]
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    avail = [t for t in tickers if t in data.columns and data[t].dropna().shape[0] > 300]
    prices = data[avail].sort_index().ffill().bfill()
    eval_start = pd.Timestamp("2021-12-01")

    print("Running TimesFM 3.0 Optimized (C=64, H=21, Top15, RiskAdj) over 5 years...")
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    m_tfm = run_config(model, prices, eval_start, context_len=64, horizon=21, top_n=15, use_znorm=True, use_sym=True, risk_adj=True)

    sub_eval = prices.loc[eval_start:]
    m_geo = calc_metrics(backtest_weights(sub_eval, build_geometric_manifold_weights(sub_eval, 60, 10, 1.5, "ME")))
    m_bh = calc_metrics(backtest_weights(sub_eval, pd.DataFrame(1.0 / sub_eval.shape[1], index=sub_eval.index, columns=sub_eval.columns), fee_bps=0.0))

    rows = [
        {"Strategy / ETF": "10D Geometric Manifold (Monthly)", **m_geo},
        {"Strategy / ETF": "TimesFM 3.0 Optimized (C=64, H=21, Top15, RiskAdj)", **m_tfm},
        {"Strategy / ETF": "Halal-Buffet (Equal-Weight B&H)", **m_bh},
    ]
    for b in benchmarks:
        s = data[b].dropna().loc[eval_start:sub_eval.index.max()]
        eq = (s / s.iloc[0]) * 100_000.0
        rows.append({"Strategy / ETF": b, **calc_metrics(eq)})

    res = pd.DataFrame(rows).sort_values("Total Return [%]", ascending=False)
    res.to_csv(os.path.join(BASE_DIR, "benchmark_5yr_all.csv"), index=False)
    print("\n================ 5-Year Backtest (2021-12-01 -> 2026-11-30) ================")
    print(res[["Strategy / ETF", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
