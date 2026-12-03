import os
import itertools
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from research_loop import calc_metrics
from research_iterations_2_4 import backtest_weights
from research_geometric_manifold import build_geometric_manifold_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SELECT_CSV = os.path.join(BASE_DIR, "data", "select", "halal-buffet.csv")

def build_clustered_manifold_weights(
    prices: pd.DataFrame,
    n_clusters: int = 4,
    n_comp: int = 2,
    lookback: int = 60,
    z_thresh: float = 1.5,
    tilt_strength: float = 0.8,
    freq: str = "ME",
):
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
            mu = win.mean(axis=0)
            sd = win.std(axis=0).replace(0, 1e-6)
            Z = ((win - mu) / sd).values  # (lookback, n_stocks)

            # ML Clustering on correlation distance matrix
            corr = np.corrcoef(Z.T)
            corr = np.nan_to_num(corr, nan=0.0)
            dist = np.sqrt(np.clip(2.0 * (1.0 - corr), 0.0, 4.0))
            np.fill_diagonal(dist, 0.0)
            Z_link = linkage(squareform(dist, checks=False), method="average")
            labels = fcluster(Z_link, t=n_clusters, criterion="maxclust") - 1

            res_full = np.zeros(n_stocks)
            z_today = Z[-1, :]

            # One local manifold per cluster
            for c in range(n_clusters):
                idx_c = np.where(labels == c)[0]
                if len(idx_c) <= 1:
                    continue
                Z_c = Z[:, idx_c]
                k_c = min(n_comp, len(idx_c) - 1)
                _, _, Vt_c = np.linalg.svd(Z_c, full_matrices=False)
                V_k = Vt_c[:k_c, :]
                z_c = z_today[idx_c]
                proj_c = (z_c @ V_k.T) @ V_k
                res_full[idx_c] = z_c - proj_c

            res_z = res_full / (np.std(res_full) + 1e-6)
            tilt = np.clip(-res_z / z_thresh, -1.0, 1.0)
            raw_w = np.clip(base_w * (1.0 + tilt_strength * tilt), 0.0, None)
            w_df.loc[dt] = raw_w / raw_w.sum() if raw_w.sum() > 0 else base_w

    return w_df.ffill().fillna(1.0 / n_stocks)

def main():
    meta = pd.read_csv(SELECT_CSV)
    tickers = meta["Ticker"].astype(str).str.strip().tolist()
    print("Loading 5-year prices for clustered-manifold parameter search...")
    data = yf.download(tickers, start="2021-09-01", end="2026-12-01", auto_adjust=True, progress=False)["Close"]
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    avail = [t for t in tickers if t in data.columns and data[t].dropna().shape[0] > 300]
    prices = data[avail].sort_index().ffill().bfill()

    in_sample = prices.loc["2021-12-01":"2024-12-31"]
    out_sample = prices.loc["2025-01-01":"2026-11-30"]
    full_5yr = prices.loc["2021-12-01":"2026-11-30"]

    grid = list(itertools.product(
        [3, 4, 5, 6],       # n_clusters
        [1, 2, 3],          # n_comp per cluster
        [40, 60, 90],       # lookback
        [1.0, 1.5, 2.0],    # z_thresh
        [0.8, 1.0],         # tilt_strength
    ))
    print(f"Searching {len(grid)} parameter combinations on In-Sample (2021-12 to 2024-12)...")

    search_rows = []
    for nc, k, lb, zt, ts in grid:
        w_is = build_clustered_manifold_weights(in_sample, nc, k, lb, zt, ts, "ME")
        m_is = calc_metrics(backtest_weights(in_sample, w_is))
        search_rows.append({
            "n_clusters": nc, "n_comp": k, "lookback": lb, "z_thresh": zt, "tilt": ts,
            "IS_Return": m_is["Total Return [%]"], "IS_Sharpe": m_is["Sharpe"], "IS_MaxDD": m_is["Max DD [%]"],
        })

    search_df = pd.DataFrame(search_rows).sort_values("IS_Sharpe", ascending=False)
    best = search_df.iloc[0]
    print(f"\nBest In-Sample Params: n_clusters={int(best['n_clusters'])}, n_comp={int(best['n_comp'])}, lookback={int(best['lookback'])}, z_thresh={best['z_thresh']}, tilt={best['tilt']}")

    # Evaluate Best Clustered Manifold vs 10D Singular Manifold vs Equal-Weight B&H
    rows = []
    for pname, sub in [("2021-2024 (In-Sample)", in_sample), ("2025-2026 (Out-of-Sample)", out_sample), ("Full 5-Year (2021-2026)", full_5yr)]:
        w_cl = build_clustered_manifold_weights(
            sub, int(best["n_clusters"]), int(best["n_comp"]), int(best["lookback"]), float(best["z_thresh"]), float(best["tilt"]), "ME"
        )
        w_10d = build_geometric_manifold_weights(sub, 60, 10, 1.5, "ME")
        w_bh = pd.DataFrame(1.0 / sub.shape[1], index=sub.index, columns=sub.columns)

        for sname, w_df in [
            ("Multi-Cluster Manifold (Optimized)", w_cl),
            ("Singular 10D Manifold", w_10d),
            ("Equal-Weight B&H", w_bh),
        ]:
            m = calc_metrics(backtest_weights(sub, w_df))
            m["Window"] = pname
            m["Strategy"] = sname
            rows.append(m)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(BASE_DIR, "research_clustered_manifolds.csv"), index=False)
    for pname in ["2021-2024 (In-Sample)", "2025-2026 (Out-of-Sample)", "Full 5-Year (2021-2026)"]:
        print(f"\n--- {pname} ---")
        print(res[res["Window"] == pname][["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
