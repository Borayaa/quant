import os
import numpy as np
import pandas as pd
from research_loop import load_halal_prices, calc_metrics, MACRO_CSV, LIGHTNING_DIR, HOT_DATA_DIR
from research_iterations_2_4 import backtest_weights
from research_geometric_manifold import build_geometric_manifold_weights

def load_halal_volumes(tickers):
    vols = {}
    for t in tickers:
        p = os.path.join(LIGHTNING_DIR, f"{t}.csv")
        if not os.path.exists(p):
            p = os.path.join(HOT_DATA_DIR, f"{t}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p, index_col="Date", parse_dates=True)
            if "Volume" in df.columns:
                vols[t] = np.log1p(df["Volume"].clip(lower=0))
    return pd.DataFrame(vols).sort_index().ffill().fillna(0.0)

def build_multimodal_manifold_weights(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    macro: pd.DataFrame,
    quality_scores: pd.Series,
    lookback: int = 60,
    n_components: int = 10,
    z_thresh: float = 1.5,
    freq: str = "ME",
):
    """
    Multi-Modal Geometric Manifold:
    - Combines Return-Manifold residual (10D SVD) + Volume-Surge z-score + Macro VIX regime + Fundamental Quality.
    - When VIX >= 22 (stress), tilts toward Fundamental Quality (ROIC * FCF Yield).
    - When VIX < 22 (normal), tilts toward Geometric Manifold out-of-bounds mean-reversion.
    """
    rets = prices.pct_change().fillna(0.0)
    vol_diff = volumes.reindex(prices.index).ffill().diff().fillna(0.0)
    vix = macro["VIXCLS"].reindex(prices.index).ffill().fillna(20.0)

    w_df = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    rebal_dates = set(prices.resample(freq).last().index)

    n_stocks = prices.shape[1]
    base_w = np.ones(n_stocks) / n_stocks
    q_z = (quality_scores.reindex(prices.columns).fillna(0.0) - quality_scores.mean()) / (quality_scores.std() + 1e-6)
    q_z = q_z.values

    for i, dt in enumerate(prices.index):
        if i < lookback:
            if dt == prices.index[0]:
                w_df.loc[dt] = base_w
            continue
        if dt in rebal_dates:
            win_r = rets.iloc[i - lookback:i]
            Z_r = ((win_r - win_r.mean()) / win_r.std().replace(0, 1e-6)).values
            _, _, Vt = np.linalg.svd(Z_r, full_matrices=False)
            V_k = Vt[:n_components, :]
            z_today = Z_r[-1, :]
            residual = z_today - (z_today @ V_k.T) @ V_k
            res_z = residual / (np.std(residual) + 1e-6)

            # Volume surge confirmation
            win_v = vol_diff.iloc[i - lookback:i]
            v_z = ((win_v.iloc[-1] - win_v.mean()) / (win_v.std() + 1e-6)).values

            # Macro-adaptive blend: normal -> manifold mean-reversion; stress -> quality + manifold
            vix_now = vix.loc[dt]
            if vix_now >= 22.0:
                score = -0.6 * res_z + 0.4 * q_z + 0.1 * np.clip(v_z, -2, 2)
            else:
                score = -0.8 * res_z + 0.2 * q_z + 0.1 * np.clip(v_z, -2, 2)

            tilt = np.clip(score / z_thresh, -1.0, 1.0)
            raw_w = np.clip(base_w * (1.0 + 0.8 * tilt), 0.0, None)
            raw_w = raw_w / raw_w.sum() if raw_w.sum() > 0 else base_w
            w_df.loc[dt] = raw_w

    return w_df.ffill().fillna(1.0 / n_stocks)

def main():
    meta, prices = load_halal_prices()
    volumes = load_halal_volumes(prices.columns)
    macro = pd.read_csv(MACRO_CSV, index_col=0, parse_dates=True)
    meta_idx = meta.set_index("Ticker").reindex(prices.columns)
    q_score = (meta_idx["ROIC (%)"].clip(lower=0).fillna(0) * meta_idx["FCF Yield (%)"].clip(lower=0).fillna(0))

    windows = {
        "2023-2024 (In-Sample)": ("2023-01-01", "2024-12-31"),
        "2025-2026 (Out-of-Sample)": ("2025-01-01", "2026-11-30"),
        "Full 2023-2026": ("2023-01-01", "2026-11-30"),
    }

    rows = []
    for wname, (start, end) in windows.items():
        sub = prices.loc[start:end].dropna(axis=1, how="all").ffill().bfill()
        w_eq = pd.DataFrame(1.0 / sub.shape[1], index=sub.index, columns=sub.columns)
        w_10d = build_geometric_manifold_weights(sub, lookback=60, n_components=10, z_thresh=1.5, freq="ME")
        w_mm = build_multimodal_manifold_weights(sub, volumes, macro, q_score, lookback=60, n_components=10, z_thresh=1.5, freq="ME")

        for sname, w_df in [
            ("Baseline Equal-Weight B&H", w_eq),
            ("10D Geometric Manifold (Price-Only)", w_10d),
            ("10D Multi-Modal Manifold (Price+Vol+Macro+Quality)", w_mm),
        ]:
            eq = backtest_weights(sub, w_df)
            m = calc_metrics(eq)
            m["Window"] = wname
            m["Strategy"] = sname
            rows.append(m)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_multimodal_manifold.csv"), index=False)
    for wname in windows:
        print(f"\n--- {wname} ---")
        print(res[res["Window"] == wname][["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
