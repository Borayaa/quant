import os
import numpy as np
import pandas as pd
import yfinance as yf
import timesfm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from research_loop import calc_metrics
from research_iterations_2_4 import backtest_weights
from research_geometric_manifold import build_geometric_manifold_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def build_clean_multicluster(prices, clip_z=2.5):
    rets = prices.pct_change().fillna(0.0)
    w_df = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    rebal = set(prices.resample("ME").last().index)
    n = prices.shape[1]
    base_w = np.ones(n) / n
    for i, dt in enumerate(prices.index):
        if i < 60:
            if dt == prices.index[0]:
                w_df.loc[dt] = base_w
            continue
        if dt in rebal:
            win = rets.iloc[i - 60:i]
            Z_raw = ((win - win.mean()) / win.std().replace(0, 1e-6)).values
            Z_clean = np.clip(Z_raw, -clip_z, clip_z) if clip_z else Z_raw
            corr = np.nan_to_num(np.corrcoef(Z_clean.T), nan=0.0)
            dist = np.sqrt(np.clip(2.0 * (1.0 - corr), 0.0, 4.0))
            np.fill_diagonal(dist, 0.0)
            labels = fcluster(linkage(squareform(dist, checks=False), method="average"), t=3, criterion="maxclust") - 1
            res_full = np.zeros(n)
            z_today = Z_raw[-1, :]
            for c in range(3):
                idx_c = np.where(labels == c)[0]
                if len(idx_c) <= 1:
                    continue
                k_c = min(3, len(idx_c) - 1)
                _, _, Vt_c = np.linalg.svd(Z_clean[:, idx_c], full_matrices=False)
                V_k = Vt_c[:k_c, :]
                z_c = z_today[idx_c]
                res_full[idx_c] = z_c - (z_c @ V_k.T) @ V_k
            res_z = res_full / (np.std(res_full) + 1e-6)
            tilt = np.clip(-res_z / 1.0, -1.0, 1.0)
            raw_w = np.clip(base_w * (1.0 + 1.0 * tilt), 0.0, None)
            w_df.loc[dt] = raw_w / raw_w.sum() if raw_w.sum() > 0 else base_w
    return w_df.ffill().fillna(1.0 / n)

def main():
    meta = pd.read_csv(os.path.join(BASE_DIR, "data", "select", "halal-buffet.csv"))
    meta["Ticker"] = meta["Ticker"].astype(str).str.strip()
    tickers = meta["Ticker"].tolist()
    benchmarks = ["SPY", "SPUS", "HLAL"]

    data = yf.download(tickers + benchmarks, start="2021-09-01", end="2026-12-01", auto_adjust=True, progress=False)["Close"]
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    avail = [t for t in tickers if t in data.columns and data[t].dropna().shape[0] > 300]
    prices = data[avail].sort_index().ffill().bfill()

    test_start, test_end = pd.Timestamp("2025-12-01"), pd.Timestamp("2026-11-30")
    sub_test = prices.loc[test_start:test_end]

    # 1. TimesFM 3.0 & TimeRSI-1.5 on 1-Year Out-of-Sample (2025-12 to 2026-11)
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    rebal_dates = [dt for dt in prices.resample("ME").last().index if test_start <= dt <= test_end]

    w_tfm = pd.DataFrame(np.nan, index=sub_test.index, columns=prices.columns)
    w_trsi = pd.DataFrame(np.nan, index=sub_test.index, columns=prices.columns)

    for dt in rebal_dates:
        idx = prices.index.searchsorted(dt)
        if idx < 64 or idx >= len(prices):
            continue
        hist = prices.iloc[idx - 64:idx]
        last_p = hist.iloc[-1].values
        vol20 = hist.pct_change().iloc[-20:].std().mean()
        inputs = [hist[col].values.astype(np.float32) for col in prices.columns]
        outputs = list(model.predict_batch(contexts=inputs, horizon=21, use_znorm=True, use_symmetric_averaging=True, return_quantiles=True))
        qs = np.array([o.quantiles[-1] for o in outputs])
        med = np.array([o.forecast[-1] for o in outputs])
        spread = np.maximum((qs[:, -1] - qs[:, 0]) / last_p, 1e-4)

        # TimesFM 3.0 Optimized (Top-15)
        ret_tfm = (med / last_p) - 1.0
        top15 = np.argsort(ret_tfm / spread)[-15:]
        wt = np.zeros(len(prices.columns)); wt[top15] = 1.0 / 15.0
        if prices.index[idx] in w_tfm.index:
            w_tfm.loc[prices.index[idx]] = wt

        # TimeRSI-1.5 Optimized (4-Yr Train Params: alpha_high=0.15, alpha_low=-0.2, top_n=12)
        alpha = 0.15 if vol20 > 0.02 else -0.20
        blended = (1.0 - alpha) * med + alpha * qs[:, 2] if alpha > 0 else (1.0 + alpha) * med + (-alpha) * qs[:, 6]
        ret_trsi = (blended / last_p) - 1.0
        top12 = np.argsort(ret_trsi / spread)[-12:]
        wr = np.zeros(len(prices.columns)); wr[top12] = 1.0 / 12.0
        if prices.index[idx] in w_trsi.index:
            w_trsi.loc[prices.index[idx]] = wr

    w_tfm = w_tfm.ffill().fillna(1.0 / prices.shape[1])
    w_trsi = w_trsi.ffill().fillna(1.0 / prices.shape[1])

    # 2. Manifold strategies (computed on full history, evaluated on 1-year OOS)
    w_mc_clean = build_clean_multicluster(prices, clip_z=2.5).loc[test_start:test_end]
    w_mc_raw = build_clean_multicluster(prices, clip_z=None).loc[test_start:test_end]
    w_10d = build_geometric_manifold_weights(prices, 60, 10, 1.5, "ME").loc[test_start:test_end]

    # 3. Halal-Buffet Equal-Weight & Market-Cap Weighted
    w_bh = pd.DataFrame(1.0 / sub_test.shape[1], index=sub_test.index, columns=sub_test.columns)
    mcap = meta.set_index("Ticker").loc[avail, "Market Cap ($B)"].astype(float)
    w_mcap_s = mcap / mcap.sum()
    w_mcap = pd.DataFrame(np.tile(w_mcap_s.values, (len(sub_test), 1)), index=sub_test.index, columns=sub_test.columns)

    rows = []
    for sname, w_df, fee in [
        ("TimeRSI-1.5 Optimized (4Yr Train -> 1Yr OOS)", w_trsi, 10.0),
        ("TimesFM 3.0 Optimized (Top-15)", w_tfm, 10.0),
        ("Multi-Cluster Manifold (K=3, Outlier-Cleaned)", w_mc_clean, 10.0),
        ("Multi-Cluster Manifold (K=3, Uncleaned)", w_mc_raw, 10.0),
        ("Singular 10D Geometric Manifold", w_10d, 10.0),
        ("Halal-Buffet (Equal-Weight B&H)", w_bh, 0.0),
        ("Halal-Buffet (Market-Cap Weighted, S&P500-style)", w_mcap, 0.0),
    ]:
        m = calc_metrics(backtest_weights(sub_test, w_df, fee_bps=fee))
        m["Strategy / ETF"] = sname
        rows.append(m)

    for b in benchmarks:
        s = data[b].dropna().loc[test_start:test_end]
        eq = (s / s.iloc[0]) * 100_000.0
        rows.append({"Strategy / ETF": b, **calc_metrics(eq)})

    res = pd.DataFrame(rows).sort_values("Total Return [%]", ascending=False)
    res.to_csv(os.path.join(BASE_DIR, "benchmark_1yr_oos.csv"), index=False)
    print("\n================ 1-Year Out-of-Sample Simulation (2025-12-01 -> 2026-11-30) ================")
    print(res[["Strategy / ETF", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
