import os
import numpy as np
import pandas as pd
from research_loop import load_halal_prices, calc_metrics
from research_iterations_2_4 import backtest_weights

def build_geometric_manifold_weights(prices: pd.DataFrame, lookback: int = 60, n_components: int = 3, z_thresh: float = 1.5, freq: str = "W-FRI"):
    """
    Maps the stock market onto a lower-dimensional Riemannian/PCA submanifold (Simons-inspired minimal variety)
    plus local peer-cluster centroids.
    At each rebalance date:
    - Fits top `n_components` PCA axes on rolling `lookback`-day standardized returns.
    - Projects each stock onto the manifold and computes its orthogonal residual (out-of-bounds distance).
    - Stocks below the lower manifold boundary (z < -z_thresh) are overweighted (Buy);
      stocks above the upper boundary (z > +z_thresh) are underweighted/trimmed (Sell).
    """
    rets = prices.pct_change().fillna(0.0)
    w_df = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    rebal_dates = set(prices.resample(freq).last().index)

    n_stocks = prices.shape[1]
    base_w = np.ones(n_stocks) / n_stocks

    for i, dt in enumerate(prices.index):
        if i < lookback:
            if dt == prices.index[0]:
                w_df.loc[dt] = base_w
            continue
        if dt in rebal_dates:
            win = rets.iloc[i - lookback:i]
            # Standardize window returns
            mu = win.mean(axis=0)
            sd = win.std(axis=0).replace(0, 1e-6)
            Z = ((win - mu) / sd).values  # shape: (lookback, n_stocks)

            # SVD for PCA manifold (top k eigen-portfolios)
            U, S, Vt = np.linalg.svd(Z, full_matrices=False)
            V_k = Vt[:n_components, :]  # (k, n_stocks)
            # Reconstruct latest day's coordinate on the manifold
            z_today = Z[-1, :]
            proj = (z_today @ V_k.T) @ V_k
            residual = z_today - proj  # out-of-bounds vector

            # Normalize residual across stocks
            res_std = np.std(residual) + 1e-6
            res_z = residual / res_std

            # Boundary action: overweight stocks below lower bound, underweight above upper bound
            tilt = np.clip(-res_z / z_thresh, -1.0, 1.0)
            raw_w = base_w * (1.0 + 0.8 * tilt)
            raw_w = np.clip(raw_w, 0.0, None)
            if raw_w.sum() > 0:
                raw_w = raw_w / raw_w.sum()
            else:
                raw_w = base_w
            w_df.loc[dt] = raw_w

    return w_df.ffill().fillna(1.0 / n_stocks)

def main():
    meta, prices = load_halal_prices()
    windows = {
        "2023-2024 (In-Sample)": ("2023-01-01", "2024-12-31"),
        "2025-2026 (Out-of-Sample)": ("2025-01-01", "2026-11-30"),
        "Full 2023-2026": ("2023-01-01", "2026-11-30"),
    }

    rows = []
    for wname, (start, end) in windows.items():
        sub = prices.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        w_eq = pd.DataFrame(1.0 / sub.shape[1], index=sub.index, columns=sub.columns)
        w_geo_w = build_geometric_manifold_weights(sub, lookback=60, n_components=3, z_thresh=1.5, freq="W-FRI")
        w_geo_m = build_geometric_manifold_weights(sub, lookback=60, n_components=3, z_thresh=1.5, freq="ME")

        for sname, w_df in [
            ("Baseline Equal-Weight B&H", w_eq),
            ("Geometric Manifold (Weekly)", w_geo_w),
            ("Geometric Manifold (Monthly)", w_geo_m),
        ]:
            eq = backtest_weights(sub, w_df)
            m = calc_metrics(eq)
            m["Window"] = wname
            m["Strategy"] = sname
            rows.append(m)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_geometric_manifold.csv"), index=False)
    for wname in windows:
        print(f"\n--- {wname} ---")
        print(res[res["Window"] == wname][["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
