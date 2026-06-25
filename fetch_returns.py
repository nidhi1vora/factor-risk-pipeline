"""Bulk-download 3 years of daily returns for the S&P 500 universe + SPY.
Writes a wide parquet (date x ticker) so downstream steps don't re-hit yfinance.
"""
import os
import time

import pandas as pd
import yfinance as yf

from universe import BENCHMARK, get_universe

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RETURNS_PATH = os.path.join(DATA_DIR, "daily_returns.parquet")
PRICES_PATH = os.path.join(DATA_DIR, "daily_prices.parquet")


def fetch_universe_returns(limit: int | None = None, period: str = "3y",
                            batch_size: int = 50) -> pd.DataFrame:
    universe = get_universe(limit=limit)
    tickers = universe["ticker"].tolist() + [BENCHMARK]
    print(f"Downloading {period} of daily closes for {len(tickers)} tickers in "
          f"batches of {batch_size}...")

    frames = []
    t0 = time.time()
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        data = yf.download(batch, period=period, interval="1d", group_by="ticker",
                            auto_adjust=True, threads=True, progress=False)
        closes = {}
        for t in batch:
            try:
                closes[t] = data[t]["Close"] if len(batch) > 1 else data["Close"]
            except KeyError:
                print(f"  WARNING: no data for {t}, dropping from universe")
        frames.append(pd.DataFrame(closes))
        print(f"  batch {i // batch_size + 1}/{(len(tickers) - 1) // batch_size + 1} done "
              f"({time.time() - t0:.0f}s elapsed)")

    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.dropna(axis=1, how="all")  # drop tickers with zero data
    returns = prices.pct_change().dropna(how="all")

    os.makedirs(DATA_DIR, exist_ok=True)
    prices.to_parquet(PRICES_PATH)
    returns.to_parquet(RETURNS_PATH)
    print(f"Done in {time.time() - t0:.0f}s. {prices.shape[1]} tickers, "
          f"{prices.shape[0]} trading days. Saved to {RETURNS_PATH}")
    return returns


def load_returns() -> pd.DataFrame:
    return pd.read_parquet(RETURNS_PATH)


def load_prices() -> pd.DataFrame:
    return pd.read_parquet(PRICES_PATH)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                         help="cap universe size (default: full S&P 500)")
    args = parser.parse_args()
    fetch_universe_returns(limit=args.limit)
