import os
import glob
import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# --- Indicator helpers ---
def SMA(series, n):
    return pd.Series(series).rolling(n).mean()

def EMA(series, n):
    return pd.Series(series).ewm(span=n, adjust=False).mean()

def RSI(series, n=14):
    delta = pd.Series(series).diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def MACD_line(series, fast=12, slow=26):
    return EMA(series, fast) - EMA(series, slow)

def MACD_signal(series, fast=12, slow=26, signal=9):
    return EMA(MACD_line(series, fast, slow), signal)

def BB_upper(series, n=20, k=2.0):
    s = pd.Series(series)
    return s.rolling(n).mean() + k * s.rolling(n).std()

def BB_lower(series, n=20, k=2.0):
    s = pd.Series(series)
    return s.rolling(n).mean() - k * s.rolling(n).std()

# --- Strategies ---
class SmaCross(Strategy):
    n1 = 20
    n2 = 50
    def init(self):
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)
    def next(self):
        if crossover(self.sma1, self.sma2):
            if not self.position.is_long:
                self.buy()
        elif crossover(self.sma2, self.sma1):
            if self.position.is_long:
                self.position.close()

class MacdOscillator(Strategy):
    def init(self):
        self.macd = self.I(MACD_line, self.data.Close, 12, 26)
        self.signal = self.I(MACD_signal, self.data.Close, 12, 26, 9)
    def next(self):
        if crossover(self.macd, self.signal):
            if not self.position.is_long:
                self.buy()
        elif crossover(self.signal, self.macd):
            if self.position.is_long:
                self.position.close()

class RsiMeanReversion(Strategy):
    low = 30
    high = 70
    def init(self):
        self.rsi = self.I(RSI, self.data.Close, 14)
    def next(self):
        if self.rsi[-1] < self.low and not self.position.is_long:
            self.buy()
        elif self.rsi[-1] > self.high and self.position.is_long:
            self.position.close()

class BollingerBandsStrategy(Strategy):
    def init(self):
        self.upper = self.I(BB_upper, self.data.Close, 20, 2.0)
        self.lower = self.I(BB_lower, self.data.Close, 20, 2.0)
    def next(self):
        price = self.data.Close[-1]
        if price < self.lower[-1] and not self.position.is_long:
            self.buy()
        elif price > self.upper[-1] and self.position.is_long:
            self.position.close()

class DualThrust(Strategy):
    n = 5
    k1 = 0.5
    k2 = 0.5
    def init(self):
        high = pd.Series(self.data.High)
        low = pd.Series(self.data.Low)
        close = pd.Series(self.data.Close)
        hh = high.rolling(self.n).max().shift(1)
        hc = close.rolling(self.n).max().shift(1)
        lc = close.rolling(self.n).min().shift(1)
        ll = low.rolling(self.n).min().shift(1)
        rng = np.maximum(hh - lc, hc - ll)
        self.buy_trig = self.I(lambda o, r: o + self.k1 * r, self.data.Open, rng)
        self.sell_trig = self.I(lambda o, r: o - self.k2 * r, self.data.Open, rng)
    def next(self):
        price = self.data.Close[-1]
        if price > self.buy_trig[-1] and not self.position.is_long:
            self.buy()
        elif price < self.sell_trig[-1] and self.position.is_long:
            self.position.close()

STRATEGIES = {
    "Dual Thrust": DualThrust,
    "MACD Oscillator": MacdOscillator,
    "RSI Mean Reversion": RsiMeanReversion,
    "Bollinger Bands": BollingerBandsStrategy,
    "SMA Crossover (20/50)": SmaCross,
}

PERIODS = {
    "Jan 2025 - Nov 2026": ("2025-01-01", "2026-11-30"),
    "Jan 2023 - Nov 2026": ("2023-01-01", "2026-11-30"),
}

def run_all():
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    results = []

    for period_name, (start, end) in PERIODS.items():
        for csv_path in csv_files:
            ticker = os.path.splitext(os.path.basename(csv_path))[0]
            df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
            df = df.loc[start:end].dropna()
            if len(df) < 60:
                continue

            bh_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100

            for strat_name, strat_cls in STRATEGIES.items():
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
    res_df.to_csv(os.path.join(os.path.dirname(DATA_DIR), "backtest_results.csv"), index=False)

    for period_name in PERIODS:
        print(f"\n================ {period_name} ================")
        sub = res_df[res_df["Period"] == period_name]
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
    run_all()
