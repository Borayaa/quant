import os
import numpy as np
import pandas as pd
from research_loop import load_halal_prices, calc_metrics, MACRO_CSV
from research_iterations_2_4 import backtest_weights

def build_macro_regime_weights(prices: pd.DataFrame, macro: pd.DataFrame, roic_fcf: pd.Series, fcf: pd.Series, top_n: int = 10):
    """
    Forward-robust macro-regime adaptive portfolio:
    - Risk-On / Normal Regime (VIX < 22): Hold Top-N Quality Compounders (ROIC * FCF Yield)
    - Stress / High-Vol Regime (VIX >= 22): Tilt 50% Quality Compounders + 50% Deep Cash-Flow Value (FCF Yield)
    Rebalanced monthly to avoid over-trading while adapting to real-world macro shifts.
    """
    vix = macro["VIXCLS"].reindex(prices.index).ffill().fillna(20.0)
    w_qual = pd.Series(0.0, index=prices.columns)
    w_qual[roic_fcf.nlargest(top_n).index] = 1.0 / top_n

    w_val = pd.Series(0.0, index=prices.columns)
    w_val[fcf.nlargest(top_n).index] = 1.0 / top_n

    w_blend = 0.5 * w_qual + 0.5 * w_val

    w_df = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    rebal_dates = set(prices.resample("ME").last().index)
    for dt in prices.index:
        if dt == prices.index[0] or dt in rebal_dates:
            w_df.loc[dt] = w_blend if vix.loc[dt] >= 22.0 else w_qual
    return w_df.ffill()

def main():
    meta, prices = load_halal_prices()
    meta_idx = meta.set_index("Ticker").reindex(prices.columns)
    macro = pd.read_csv(MACRO_CSV, index_col=0, parse_dates=True)

    fcf = meta_idx["FCF Yield (%)"].clip(lower=0).fillna(0)
    roic = meta_idx["ROIC (%)"].clip(lower=0).fillna(0)
    roic_fcf = roic * fcf

    # Rolling 1-year walk-forward windows to test consistency across different market regimes
    windows = {
        "2023 (Rate Hike Peak)": ("2023-01-01", "2023-12-31"),
        "2024 (Soft Landing)": ("2024-01-01", "2024-12-31"),
        "2025 (Tariff/Vol Shock)": ("2025-01-01", "2025-12-31"),
        "2026 YTD (Jan-Nov)": ("2026-01-01", "2026-11-30"),
        "Full 2023-2026": ("2023-01-01", "2026-11-30"),
    }

    rows = []
    for wname, (start, end) in windows.items():
        sub = prices.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        w_eq = pd.DataFrame(1.0 / sub.shape[1], index=sub.index, columns=sub.columns)
        w_macro = build_macro_regime_weights(sub, macro, roic_fcf, fcf, top_n=10)

        for sname, w_df in [("Equal-Weight B&H", w_eq), ("Macro-Regime Quality/Value (VIX-Adaptive)", w_macro)]:
            eq = backtest_weights(sub, w_df)
            m = calc_metrics(eq)
            m["Window"] = wname
            m["Strategy"] = sname
            rows.append(m)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_macro_adaptive.csv"), index=False)
    print(res[["Window", "Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
