"""S&P 500 universe + GICS sector mapping, pulled live from Wikipedia.

Caches to disk so the pipeline doesn't re-scrape Wikipedia on every run.
"""
import io
import os

import pandas as pd
import requests

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CACHE_PATH = os.path.join(os.path.dirname(__file__), "data", "sp500_universe.csv")
BENCHMARK = "SPY"


def fetch_sp500(force_refresh: bool = False) -> pd.DataFrame:
    if not force_refresh and os.path.exists(CACHE_PATH):
        return pd.read_csv(CACHE_PATH)

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = requests.get(WIKI_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    table = pd.read_html(io.StringIO(resp.text))[0]
    df = table[["Symbol", "Security", "GICS Sector"]].rename(
        columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)  # yfinance convention (BRK.B -> BRK-B)

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    df.to_csv(CACHE_PATH, index=False)
    return df


def get_universe(limit: int | None = None) -> pd.DataFrame:
    """Returns ticker/name/sector. `limit` caps the universe size (useful for
    fast local runs); the full pipeline is designed to scale to all ~500."""
    df = fetch_sp500()
    if limit:
        df = df.head(limit)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = fetch_sp500(force_refresh=True)
    print(f"Fetched {len(df)} S&P 500 constituents")
    print(df["sector"].value_counts())
