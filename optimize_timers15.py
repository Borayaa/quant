import os
import itertools
import numpy as np
import pandas as pd
import yfinance as yf
import timesfm
from research_loop import calc_metrics
from research_iterations_2_4 import backtest_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    meta = pd.read_csv(os.path.join(BASE_DIR, "data", "select", "halal-buffet.csv"))
    tickers = meta["Ticker"].astype(str).str.strip().tolist()
    data = yf.download(tickers, start="2021-09-01", end="2026-12-01", auto_adjust=True, progress=False)["Close"]
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    avail = [t for t in tickers if t in data.columns and data[t].dropna().shape[0] > 300]
    prices = data[avail].sort_index().ffill().bfill()

    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    eval_start = pd.Timestamp("2021-12-01")
    rebal_dates = [dt for dt in prices.resample("ME").last().index if dt >= eval_start]

    print("Caching monthly TimesFM 3.0 quantile forecasts (5-year window)...")
    cache = []
    for dt in rebal_dates:
        idx = prices.index.searchsorted(dt)
        if idx < 64 or idx >= len(prices):
            continue
        hist = prices.iloc[idx - 64:idx]
        last_p = hist.iloc[-1].values
        vol20 = hist.pct_change().iloc[-20:].std().mean()
        inputs = [hist[col].values.astype(np.float32) for col in prices.columns]
        outputs = list(model.predict_batch(
            contexts=inputs, horizon=21, use_znorm=True, use_symmetric_averaging=True, return_quantiles=True
        ))
        qs = np.array([o.quantiles[-1] for o in outputs])
        med = np.array([o.forecast[-1] for o in outputs])
        cache.append((idx, prices.index[idx], last_p, vol20, med, qs))

    sub_eval = prices.loc[eval_start:]
    grid = list(itertools.product(
        [0.0, 0.3, 0.6],        # err_wt (error correction weight)
        [0.015, 0.020],         # vol_thresh
        [0.15, 0.30],           # alpha_high (conservative q30 blend)
        [-0.20, 0.0],           # alpha_low (growth q70 blend)
        [10, 12, 15],           # top_n
    ))
    print(f"Sweeping {len(grid)} TimeRSI-1.5 parameter combinations...")

    rows = []
    for err_wt, vt, ah, al, top_n in grid:
        w_df = pd.DataFrame(np.nan, index=sub_eval.index, columns=prices.columns)
        bias_ema = np.zeros(len(prices.columns))
        prev_pred = None
        prev_p = None

        for idx, target_dt, last_p, vol20, med, qs in cache:
            if prev_pred is not None and err_wt > 0:
                actual_ret = (last_p / prev_p) - 1.0
                bias_ema = (1.0 - err_wt) * bias_ema + err_wt * (actual_ret - prev_pred)

            alpha = ah if vol20 > vt else al
            if alpha > 0:
                blended = (1.0 - alpha) * med + alpha * qs[:, 2]
            elif alpha < 0:
                blended = (1.0 + alpha) * med + (-alpha) * qs[:, 6]
            else:
                blended = med

            pred_ret = (blended / last_p) - 1.0 + (bias_ema if err_wt > 0 else 0.0)
            spread = np.maximum((qs[:, -1] - qs[:, 0]) / last_p, 1e-4)
            top_idx = np.argsort(pred_ret / spread)[-top_n:]
            w = np.zeros(len(prices.columns))
            w[top_idx] = 1.0 / len(top_idx)
            if target_dt in w_df.index:
                w_df.loc[target_dt] = w
            prev_pred = (med / last_p) - 1.0
            prev_p = last_p

        w_df = w_df.ffill().fillna(1.0 / prices.shape[1])
        m = calc_metrics(backtest_weights(sub_eval, w_df))
        m.update({"err_wt": err_wt, "vol_thresh": vt, "alpha_high": ah, "alpha_low": al, "top_n": top_n})
        rows.append(m)

    res = pd.DataFrame(rows).sort_values("Total Return [%]", ascending=False)
    res.to_csv(os.path.join(BASE_DIR, "optimize_timers15.csv"), index=False)
    print("\n================ Top 5 TimeRSI-1.5 Configurations (5-Year: 2021-2026) ================")
    print(res.head(5)[["err_wt", "vol_thresh", "alpha_high", "alpha_low", "top_n", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
