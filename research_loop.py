import os
import glob
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIGHTNING_DIR = "/dev/shm/quant_lightning"
HOT_DATA_DIR = os.path.join(BASE_DIR, "data")
SELECT_CSV = os.path.join(HOT_DATA_DIR, "select", "halal-buffet.csv")
MACRO_CSV = os.path.join(LIGHTNING_DIR, "macro_events_daily.csv")

def load_halal_prices():
    meta = pd.read_csv(SELECT_CSV)
    meta["Ticker"] = meta["Ticker"].astype(str).str.strip()
    prices = {}
    for t in meta["Ticker"]:
        p = os.path.join(LIGHTNING_DIR, f"{t}.csv")
        if not os.path.exists(p):
            p = os.path.join(HOT_DATA_DIR, f"{t}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p, index_col="Date", parse_dates=True)
            if "Close" in df.columns and len(df) > 60:
                prices[t] = df["Close"]
    price_df = pd.DataFrame(prices).sort_index().ffill()
    return meta, price_df

def calc_metrics(equity: pd.Series):
    equity = equity.dropna()
    ret = equity.pct_change().dropna()
    total_ret = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    days = (equity.index[-1] - equity.index[0]).days
    years = max(days / 365.25, 1e-6)
    cagr = ((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) * 100
    sharpe = (ret.mean() / ret.std()) * np.sqrt(252) if ret.std() > 0 else 0.0
    downside = ret[ret < 0]
    sortino = (ret.mean() / downside.std()) * np.sqrt(252) if len(downside) > 0 and downside.std() > 0 else 0.0
    roll_max = equity.cummax()
    max_dd = ((equity / roll_max) - 1).min() * 100
    return {
        "Total Return [%]": round(total_ret, 2),
        "CAGR [%]": round(cagr, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "Max DD [%]": round(max_dd, 2),
    }

def main():
    meta, prices = load_halal_prices()
    periods = {
        "2023-2026": ("2023-01-01", "2026-11-30"),
        "2025-2026": ("2025-01-01", "2026-11-30"),
    }
    print(f"Loaded {prices.shape[1]} tickers from halal-buffet.csv ({prices.index.min().date()} -> {prices.index.max().date()})")

    # Iteration 1: Equal-Weight Buy & Hold Baseline + Factor Attribution
    for pname, (start, end) in periods.items():
        sub = prices.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        norm = sub / sub.iloc[0]
        eq_bh = norm.mean(axis=1) * 100_000
        m = calc_metrics(eq_bh)
        print(f"\n[Baseline Equal-Weight Buy & Hold | {pname}] -> {m}")

        # Factor correlation with individual stock returns
        stock_rets = (sub.iloc[-1] / sub.iloc[0] - 1) * 100
        merged = meta.set_index("Ticker").loc[stock_rets.index].copy()
        merged["Return [%]"] = stock_rets
        num_cols = ["Market Cap ($B)", "Margin of Safety (%)", "FCF Yield (%)", "ROIC (%)"]
        corrs = merged[num_cols].corrwith(merged["Return [%]"]).round(3)
        print(f"Factor Correlations with {pname} Return:")
        print(corrs.to_string())
        print(f"Top 5 Performers ({pname}):")
        print(merged["Return [%]"].sort_values(ascending=False).head(5).round(2).to_string())

if __name__ == "__main__":
    main()
