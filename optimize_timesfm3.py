import os
import numpy as np
import pandas as pd
import timesfm
from research_loop import load_halal_prices, calc_metrics
from research_iterations_2_4 import backtest_weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_config(model, sub, eval_start, context_len=128, horizon=21, top_n=15, use_znorm=True, use_sym=True, risk_adj=False):
    rebal_dates = [dt for dt in sub.resample("ME").last().index if dt >= eval_start]
    w_df = pd.DataFrame(np.nan, index=sub.loc[eval_start:].index, columns=sub.columns)

    for dt in rebal_dates:
        idx = sub.index.searchsorted(dt)
        if idx < context_len or idx >= len(sub):
            continue
        hist = sub.iloc[idx - context_len:idx]
        inputs = [hist[col].values.astype(np.float32) for col in sub.columns]
        outputs = list(model.predict_batch(
            contexts=inputs,
            horizon=horizon,
            use_znorm=use_znorm,
            use_symmetric_averaging=use_sym,
            return_quantiles=risk_adj,
        ))
        last_prices = hist.iloc[-1].values
        preds = np.array([o.forecast[-1] for o in outputs])
        pred_ret = (preds / last_prices) - 1.0

        if risk_adj and outputs[0].quantiles is not None:
            # Uncertainty = q90 - q10 at horizon end
            qs = np.array([o.quantiles[-1] for o in outputs])
            spread = np.maximum((qs[:, -1] - qs[:, 0]) / last_prices, 1e-4)
            score = pred_ret / spread
        else:
            score = pred_ret

        top_idx = np.argsort(score)[-top_n:]
        w = np.zeros(len(sub.columns))
        w[top_idx] = 1.0 / len(top_idx)
        target_dt = sub.index[idx]
        if target_dt in w_df.index:
            w_df.loc[target_dt] = w

    w_df = w_df.ffill().fillna(1.0 / sub.shape[1])
    sub_eval = sub.loc[eval_start:]
    m = calc_metrics(backtest_weights(sub_eval, w_df))
    m.update({
        "Context": context_len, "Horizon": horizon, "TopN": top_n,
        "ZNorm": use_znorm, "SymAvg": use_sym, "RiskAdj": risk_adj,
    })
    return m

def main():
    _, prices = load_halal_prices()
    sub = prices.loc["2024-01-01":"2026-11-30"].dropna(axis=1, how="all").ffill().bfill()
    eval_start = pd.Timestamp("2025-01-01")
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")

    configs = [
        (128, 21, 15, True, True, False),
        (128, 21, 15, True, True, True),
        (64, 21, 15, True, True, True),
        (252, 21, 20, True, True, True),
        (128, 10, 15, True, True, True),
        (252, 5, 15, True, False, False),
    ]

    rows = []
    for c in configs:
        print(f"Testing config: Context={c[0]}, Horizon={c[1]}, TopN={c[2]}, ZNorm={c[3]}, Sym={c[4]}, RiskAdj={c[5]}...")
        m = run_config(model, sub, eval_start, *c)
        rows.append(m)
        print(f"  -> Return: {m['Total Return [%]']}%, Sharpe: {m['Sharpe']}, Max DD: {m['Max DD [%]']}%")

    res = pd.DataFrame(rows).sort_values("Total Return [%]", ascending=False)
    res.to_csv(os.path.join(BASE_DIR, "optimize_timesfm3.csv"), index=False)
    print("\n================ TimesFM 3.0 Optimization Results (2025-2026) ================")
    print(res[["Context", "Horizon", "TopN", "ZNorm", "SymAvg", "RiskAdj", "Total Return [%]", "CAGR [%]", "Sharpe", "Max DD [%]"]].to_string(index=False))

if __name__ == "__main__":
    main()
