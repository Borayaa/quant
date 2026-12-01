import os
import numpy as np
import pandas as pd
from research_loop import load_halal_prices, calc_metrics, MACRO_CSV

def backtest_weights(prices: pd.DataFrame, weights_df: pd.DataFrame, fee_bps: float = 10.0):
    """Simulate a portfolio with dynamic daily/periodic target weights."""
    rets = prices.pct_change().fillna(0.0)
    w = weights_df.reindex(prices.index).ffill().fillna(0.0)
    # Shift weights by 1 day to avoid lookahead bias
    w_shifted = w.shift(1).fillna(0.0)
    turnover = (w_shifted - w_shifted.shift(1).fillna(0.0)).abs().sum(axis=1)
    port_ret = (w_shifted * rets).sum(axis=1) - turnover * (fee_bps / 10000.0)
    equity = (1.0 + port_ret).cumprod() * 100_000.0
    return equity

def make_static_rebal_weights(prices: pd.DataFrame, base_weights: pd.Series, freq: str = "QE"):
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    rebal_dates = prices.resample(freq).first().index
    for dt in prices.index:
        if dt in rebal_dates or dt == prices.index[0]:
            w.loc[dt] = base_weights.reindex(prices.columns).fillna(0.0)
        else:
            w.loc[dt] = np.nan
    return w.ffill()

def make_momentum_weights(prices: pd.DataFrame, lookback: int = 126, top_n: int = 10, freq: str = "ME", quality_scores: pd.Series = None):
    mom = prices.pct_change(lookback)
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    rebal_dates = set(prices.resample(freq).last().index)
    current_w = pd.Series(0.0, index=prices.columns)

    for i, dt in enumerate(prices.index):
        if i < lookback:
            current_w[:] = 1.0 / len(prices.columns)
        elif dt in rebal_dates:
            scores = mom.loc[dt].dropna()
            if quality_scores is not None:
                # Z-score blend: 50% Momentum + 50% Quality
                m_z = (scores - scores.mean()) / (scores.std() + 1e-9)
                q_sub = quality_scores.reindex(scores.index).fillna(0.0)
                q_z = (q_sub - q_sub.mean()) / (q_sub.std() + 1e-9)
                scores = 0.5 * m_z + 0.5 * q_z
            top = scores.nlargest(top_n).index
            current_w[:] = 0.0
            current_w[top] = 1.0 / len(top)
        w.loc[dt] = current_w
    return w

def main():
    meta, prices = load_halal_prices()
    meta_idx = meta.set_index("Ticker").reindex(prices.columns)
    macro = pd.read_csv(MACRO_CSV, index_col=0, parse_dates=True)

    periods = {
        "2023-2026": ("2023-01-01", "2026-11-30"),
        "2025-2026": ("2025-01-01", "2026-11-30"),
    }

    fcf = meta_idx["FCF Yield (%)"].clip(lower=0).fillna(0)
    mos = meta_idx["Margin of Safety (%)"].clip(lower=0).fillna(0)
    roic = meta_idx["ROIC (%)"].clip(lower=0).fillna(0)
    q_score = (roic * fcf)

    all_rows = []
    for pname, (start, end) in periods.items():
        sub = prices.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        vol = sub.pct_change().std().replace(0, np.nan).fillna(1.0)
        inv_vol = (1.0 / vol)

        strategies = {
            "0. Baseline Equal-Weight B&H": pd.DataFrame(1.0 / sub.shape[1], index=sub.index, columns=sub.columns),
            "1. FCF Yield Weighted (Annual)": make_static_rebal_weights(sub, fcf / fcf.sum(), "YE"),
            "2. Margin of Safety Weighted (Annual)": make_static_rebal_weights(sub, mos / mos.sum(), "YE"),
            "3. Quality (ROIC*FCF) Weighted (Annual)": make_static_rebal_weights(sub, q_score / q_score.sum(), "YE"),
            "4. Inverse Volatility (Quarterly)": make_static_rebal_weights(sub, inv_vol / inv_vol.sum(), "QE"),
            "5. Top-10 FCF Yield (Annual)": make_static_rebal_weights(sub, pd.Series(1.0/10, index=fcf.nlargest(10).index), "YE"),
            "6. Top-15 FCF Yield (Annual)": make_static_rebal_weights(sub, pd.Series(1.0/15, index=fcf.nlargest(15).index), "YE"),
            "7. Top-10 ROIC*FCF (Annual)": make_static_rebal_weights(sub, pd.Series(1.0/10, index=q_score.nlargest(10).index), "YE"),
            "8. Top-10 6M Momentum (Monthly)": make_momentum_weights(sub, lookback=126, top_n=10, freq="ME"),
            "9. Top-10 6M Momentum (Quarterly)": make_momentum_weights(sub, lookback=126, top_n=10, freq="QE"),
            "10. Top-10 QARP (Mom+Quality, Monthly)": make_momentum_weights(sub, lookback=126, top_n=10, freq="ME", quality_scores=q_score),
            "11. Top-15 QARP (Mom+Quality, Quarterly)": make_momentum_weights(sub, lookback=126, top_n=15, freq="QE", quality_scores=q_score),
        }

        # Iteration 4: Macro VIX Dip-Deployment on Top-10 FCF Yield
        vix = macro["VIXCLS"].reindex(sub.index).ffill().fillna(20.0)
        w_vix = make_static_rebal_weights(sub, pd.Series(1.0/10, index=fcf.nlargest(10).index), "YE")
        # 85% core, 100% when VIX > 25
        scale = np.where(vix > 25.0, 1.0, 0.85)
        strategies["12. Top-10 FCF + VIX>25 Dip-Deploy"] = w_vix.mul(scale, axis=0)

        for sname, w_df in strategies.items():
            eq = backtest_weights(sub, w_df)
            m = calc_metrics(eq)
            m["Period"] = pname
            m["Strategy"] = sname
            all_rows.append(m)

    res = pd.DataFrame(all_rows)
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_iterations_2_4.csv"), index=False)
    for pname in periods:
        print(f"\n================ {pname} ================")
        sub_res = res[res["Period"] == pname].sort_values("Total Return [%]", ascending=False)
        print(sub_res[["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
