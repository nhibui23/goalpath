"""
Pull monthly adjusted closes for GoalPath's 17 ETFs from Yahoo Finance (yahooquery)
and save monthly returns to data/returns.csv, which the app reads.

Run this on your laptop before deploying, and again whenever you want fresher data:
    python build_data.py
"""
import time
from pathlib import Path

import pandas as pd
from yahooquery import Ticker

from goalpath_model import ALL_TICKERS

OUT = Path(__file__).parent / "data" / "returns.csv"


def monthly_prices(tickers):
    for attempt in range(1, 4):                        # Yahoo sometimes fails; retry
        hist = Ticker(tickers, timeout=30).history(period="max", interval="1mo")
        if isinstance(hist, pd.DataFrame) and "adjclose" in hist.columns:
            break
        print(f"Yahoo returned no data (attempt {attempt}/3), retrying...")
        time.sleep(5 * attempt)
    else:
        raise RuntimeError(f"Yahoo Finance did not return prices: {hist}")
    df = hist.reset_index()[["symbol", "date", "adjclose"]]
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    df["month"] = df["date"].dt.to_period("M")
    prices = df.sort_values("date").groupby(["month", "symbol"])["adjclose"].last().unstack("symbol")
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise RuntimeError(f"No data for: {missing}")
    return prices[tickers]


if __name__ == "__main__":
    prices = monthly_prices(ALL_TICKERS)
    current = pd.Timestamp.today().to_period("M")
    prices = prices[prices.index < current]            # drop the unfinished current month
    returns = prices.pct_change(fill_method=None).dropna()   # common window for all 13 funds
    returns.index = returns.index.to_timestamp("M")
    OUT.parent.mkdir(exist_ok=True)
    returns.to_csv(OUT)
    print(f"Saved {OUT}: {len(returns)} months x {returns.shape[1]} funds, "
          f"{returns.index[0]:%b %Y} - {returns.index[-1]:%b %Y}, missing values: {returns.isna().sum().sum()}")
    print("Years covered include 2008:", 2008 in returns.index.year, "| 2020:", 2020 in returns.index.year,
          "| 2022:", 2022 in returns.index.year)
