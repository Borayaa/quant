import os
import numpy as np
import pandas as pd
import timesfm
from research_loop import load_halal_prices, calc_metrics
from research_iterations_2_4 import backtest_weights
from research_geometric_manifold import build_geometric_manifold_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    _, prices = load_halal_prices()
    sub = prices.loc["2024-01-01":"2026-11-30"].dropna(axis=1, how="all").ffill().bfill()
    eval_start = pd.Timestamp("2025-01-01")

    print("Loading google/timesfm-3.0-pytorch...")
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    print("TimesFM 3.0 loaded! Running monthly zero-shot forecasts on 2025-2026...")

    rebal_dates = [dt for dt in sub.resample("ME").last().index if dt >= eval_start]
    w_df = pd.DataFrame(np.nan, index=sub.loc[eval_start:].index, columns=sub.columns)

    horizon = 21
    context_len = 252

    for dt in rebal_dates:
        idx = sub.index.searchsorted(dt)
        if idx < context_len or idx >= len(sub):
            continue
        hist = sub.iloc[idx - context_len:idx]
        inputs = [hist[col].values.astype(np.float32) for col in sub.columns]
        outputs = list(model.predict_batch(contexts=inputs, horizon=horizon))
        point_forecast = np.array([o.forecast for o in outputs])
        # Predicted 21-day return
        last_prices = hist.iloc[-1].values
        pred_ret = (point_forecast[:, -1] / last_prices) - 1.0
        top_idx = np.argsort(pred_ret)[-10:]
        w = np.zeros(len(sub.columns))
        w[top_idx] = 1.0 / len(top_idx)
        target_dt = sub.index[idx]
        if target_dt in w_df.index:
            w_df.loc[target_dt] = w

    w_df = w_df.ffill().fillna(1.0 / sub.shape[1])
    sub_eval = sub.loc[eval_start:]

    m_tfm = calc_metrics(backtest_weights(sub_eval, w_df))
    m_geo = calc_metrics(backtest_weights(sub_eval, build_geometric_manifold_weights(sub_eval, 60, 10, 1.5, "ME")))
    m_bh = calc_metrics(backtest_weights(sub_eval, pd.DataFrame(1.0 / sub_eval.shape[1], index=sub_eval.index, columns=sub_eval.columns)))

    res = pd.DataFrame([
        {"Strategy": "TimesFM 3.0 Zero-Shot (Top-10 Monthly)", **m_tfm},
        {"Strategy": "10D Geometric Manifold (Monthly)", **m_geo},
        {"Strategy": "Baseline Equal-Weight B&H", **m_bh},
    ]).sort_values("Total Return [%]", ascending=False)
    res.to_csv(os.path.join(BASE_DIR, "benchmark_timesfm3.csv"), index=False)
    print("\n================ 2025-2026 Benchmark: TimesFM 3.0 vs Geometric Manifold ================")
    print(res[["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
