import os
import numpy as np
import pandas as pd
import timesfm
from research_loop import load_halal_prices, calc_metrics, MACRO_CSV
from research_iterations_2_4 import backtest_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    _, prices = load_halal_prices()
    sub = prices.loc["2024-01-01":"2026-11-30"].dropna(axis=1, how="all").ffill().bfill()
    macro = pd.read_csv(os.path.join(BASE_DIR, "data", "events", "macro_events_daily.csv"), index_col=0, parse_dates=True)
    vix = macro["VIXCLS"].reindex(sub.index).ffill().bfill().values.astype(np.float32)

    eval_start = pd.Timestamp("2025-01-01")
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")

    rebal_dates = [dt for dt in sub.resample("ME").last().index if dt >= eval_start]
    w_df = pd.DataFrame(np.nan, index=sub.loc[eval_start:].index, columns=sub.columns)

    horizon = 21
    context_len = 252
    spy_proxy = sub.mean(axis=1).values.astype(np.float32)

    print("Running TimesFM 3.0 Multivariate (with VIX + Market-Mode covariates) on 2025-2026...")
    for dt in rebal_dates:
        idx = sub.index.searchsorted(dt)
        if idx < context_len or idx >= len(sub):
            continue
        hist = sub.iloc[idx - context_len:idx]
        inputs = [hist[col].values.astype(np.float32) for col in sub.columns]
        vix_ctx = vix[idx - context_len:idx]
        mkt_ctx = spy_proxy[idx - context_len:idx]
        # Stack 2 covariates per stock: (2, context_len)
        covs = [np.vstack([vix_ctx, mkt_ctx]) for _ in sub.columns]

        outputs = list(model.predict_batch(
            contexts=inputs,
            horizon=horizon,
            past_only_covariates=covs,
        ))
        point_forecast = np.array([o.forecast for o in outputs])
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
    m_mv = calc_metrics(backtest_weights(sub_eval, w_df))

    print("\n================ 2025-2026: TimesFM 3.0 Multivariate ================")
    print(pd.DataFrame([{"Strategy": "TimesFM 3.0 Multivariate (VIX + Market Covariates)", **m_mv}])[["Strategy", "Total Return [%]", "CAGR [%]", "Sharpe", "Sortino", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
