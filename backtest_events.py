import os
import shutil
import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy
from backtest_strategies import RSI, BB_upper, BB_lower, PERIODS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HOT_DATA_DIR = os.path.join(BASE_DIR, "data")
LIGHTNING_DIR = "/dev/shm/quant_lightning"
SELECT_CSV = os.path.join(HOT_DATA_DIR, "select", "halal-buffet.csv")
MACRO_CSV = os.path.join(HOT_DATA_DIR, "events", "macro_events_daily.csv")
OUT_CSV = os.path.join(BASE_DIR, "backtest_events_results.csv")

def stage_to_lightning_disk(tickers):
    os.makedirs(LIGHTNING_DIR, exist_ok=True)
    shutil.copy2(MACRO_CSV, os.path.join(LIGHTNING_DIR, "macro_events_daily.csv"))
    staged = 0
    for t in tickers:
        src = os.path.join(HOT_DATA_DIR, f"{t}.csv")
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(LIGHTNING_DIR, f"{t}.csv"))
            staged += 1
    print(f"Staged {staged} tickers + macro events to Lightning Disk ({LIGHTNING_DIR})")

class MacroEventBollinger(Strategy):
    def init(self):
        self.upper = self.I(BB_upper, self.data.Close, 20, 2.0)
        self.lower = self.I(BB_lower, self.data.Close, 20, 2.0)
        self.rsi = self.I(RSI, self.data.Close, 14)

    def next(self):
        price = self.data.Close[-1]
        vix = self.data.VIXCLS[-1]
        if not self.position.is_long:
            # Buy oversold in normal/elevated vol, or deep fear capitulation
            if (price < self.lower[-1] and vix < 35) or (vix > 25 and self.rsi[-1] < 30):
                self.buy()
        else:
            # Exit on upper band or extreme systemic panic (VIX > 40)
            if price > self.upper[-1] or vix > 40:
                self.position.close()

class MacroEventRSI(Strategy):
    def init(self):
        self.rsi = self.I(RSI, self.data.Close, 14)

    def next(self):
        vix = self.data.VIXCLS[-1]
        fed_pause = self.data.FED_HIKE_PAUSE[-1]
        if not self.position.is_long:
            if (self.rsi[-1] < 35 and fed_pause) or (self.rsi[-1] < 28 and vix < 35):
                self.buy()
        else:
            if self.rsi[-1] > 70 or vix > 40:
                self.position.close()

EVENT_STRATEGIES = {
    "Macro-Event Bollinger": MacroEventBollinger,
    "Macro-Event RSI": MacroEventRSI,
}

def main():
    select_df = pd.read_csv(SELECT_CSV)
    tickers = select_df["Ticker"].dropna().astype(str).str.strip().tolist()
    stage_to_lightning_disk(tickers)

    macro = pd.read_csv(os.path.join(LIGHTNING_DIR, "macro_events_daily.csv"), index_col=0, parse_dates=True)
    macro["FED_HIKE_PAUSE"] = macro["FED_HIKE_PAUSE"].astype(float)

    results = []
    for period_name, (start, end) in PERIODS.items():
        for ticker in tickers:
            csv_path = os.path.join(LIGHTNING_DIR, f"{ticker}.csv")
            if not os.path.exists(csv_path):
                continue
            df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
            df = df.join(macro[["VIXCLS", "YIELD_SPREAD_10Y_2Y", "FED_HIKE_PAUSE"]], how="left").ffill().bfill()
            df = df.loc[start:end].dropna()
            if len(df) < 60:
                continue

            bh_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100

            for strat_name, strat_cls in EVENT_STRATEGIES.items():
                bt = Backtest(df, strat_cls, cash=100_000, commission=0.001, finalize_trades=True)
                stats = bt.run()
                results.append({
                    "Period": period_name,
                    "Ticker": ticker,
                    "Strategy": strat_name,
                    "Return [%]": stats["Return [%]"],
                    "Buy & Hold [%]": bh_ret,
                    "Sharpe Ratio": stats["Sharpe Ratio"] if pd.notna(stats["Sharpe Ratio"]) else 0.0,
                    "Max Drawdown [%]": stats["Max. Drawdown [%]"],
                    "Win Rate [%]": stats["Win Rate [%]"] if pd.notna(stats["Win Rate [%]"]) else 0.0,
                    "Trades": stats["# Trades"],
                })

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_CSV, index=False)

    for period_name in PERIODS:
        sub = res_df[res_df["Period"] == period_name]
        n_tickers = sub["Ticker"].nunique()
        print(f"\n================ {period_name} ({n_tickers} tickers) [EVENT-DRIVEN] ================")
        summary = sub.groupby("Strategy").agg({
            "Return [%]": "mean",
            "Buy & Hold [%]": "mean",
            "Sharpe Ratio": "mean",
            "Max Drawdown [%]": "mean",
            "Win Rate [%]": "mean",
            "Trades": "mean",
        }).sort_values("Return [%]", ascending=False)
        print(summary.round(2).to_string())

if __name__ == "__main__":
    main()
