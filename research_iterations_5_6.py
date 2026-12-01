import os
import glob
import numpy as np
import pandas as pd
from research_loop import load_halal_prices, calc_metrics, HOT_DATA_DIR
from research_iterations_2_4 import backtest_weights, make_static_rebal_weights, make_momentum_weights

def run_full_universe_momentum():
    csv_files = sorted(glob.glob(os.path.join(HOT_DATA_DIR, "*.csv")))
    print(f"Scanning {len(csv_files)} tickers for liquid US stocks (Price > $5, Avg Dollar Vol > $10M)...")
    closes = {}
    for p in csv_files:
        t = os.path.splitext(os.path.basename(p))[0]
        try:
            df = pd.read_csv(p, index_col="Date", parse_dates=True, usecols=["Date", "Close", "Volume"])
            if len(df) < 500:
                continue
            avg_dv = (df["Close"] * df["Volume"]).mean()
            if df["Close"].iloc[-1] > 5.0 and avg_dv > 10_000_000:
                closes[t] = df["Close"]
        except Exception:
            continue

    univ = pd.DataFrame(closes).sort_index().ffill()
    print(f"Liquid universe size: {univ.shape[1]} stocks")

    results = []
    for pname, (start, end) in [("2023-2026", ("2023-01-01", "2026-11-30")), ("2025-2026", ("2025-01-01", "2026-11-30"))]:
        sub = univ.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        w_mom = make_momentum_weights(sub, lookback=126, top_n=20, freq="ME")
        eq = backtest_weights(sub, w_mom)
        m = calc_metrics(eq)
        m["Period"] = pname
        m["Strategy"] = f"Full-Universe Top-20 6M Mom ({sub.shape[1]} liquid stocks)"
        results.append(m)
    return results

def run_walk_forward_halal():
    meta, prices = load_halal_prices()
    meta_idx = meta.set_index("Ticker").reindex(prices.columns)
    fcf = meta_idx["FCF Yield (%)"].clip(lower=0).fillna(0)
    roic = meta_idx["ROIC (%)"].clip(lower=0).fillna(0)
    q_score = roic * fcf

    wf_periods = {
        "2023-2024 (In-Sample)": ("2023-01-01", "2024-12-31"),
        "2025-2026 (Out-of-Sample)": ("2025-01-01", "2026-11-30"),
    }

    rows = []
    for pname, (start, end) in wf_periods.items():
        sub = prices.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        strats = {
            "Baseline Equal-Weight B&H": pd.DataFrame(1.0 / sub.shape[1], index=sub.index, columns=sub.columns),
            "Top-10 ROIC*FCF (Annual)": make_static_rebal_weights(sub, pd.Series(1.0/10, index=q_score.nlargest(10).index), "YE"),
            "Top-10 FCF Yield (Annual)": make_static_rebal_weights(sub, pd.Series(1.0/10, index=fcf.nlargest(10).index), "YE"),
            "Top-10 QARP (Mom+Quality, Monthly)": make_momentum_weights(sub, lookback=126, top_n=10, freq="ME", quality_scores=q_score),
        }
        for sname, w_df in strats.items():
            eq = backtest_weights(sub, w_df)
            m = calc_metrics(eq)
            m["Period"] = pname
            m["Strategy"] = sname
            rows.append(m)
    return rows

def main():
    univ_res = run_full_universe_momentum()
    print("\n================ Iteration 5: Full-Universe Liquid Momentum ================")
    print(pd.DataFrame(univ_res)[["Period", "Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Max DD [%]"]].to_string(index=False))

    wf_res = run_walk_forward_halal()
    print("\n================ Iteration 6: Walk-Forward Validation (halal-buffet.csv) ================")
    wf_df = pd.DataFrame(wf_res)
    for pname in ["2023-2024 (In-Sample)", "2025-2026 (Out-of-Sample)"]:
        print(f"\n--- {pname} ---")
        print(wf_df[wf_df["Period"] == pname].sort_values("Total Return [%]", ascending=False)[["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
