"""Rolling 252-day factor exposures per stock -- this is the genuinely CPU-heavy
version of the regression step (full-sample OLS over 503 stocks runs in ~3s,
too cheap to show a meaningful parallel speedup). A rolling-window regression
recomputes betas at every trading day in the sample, which is what a real risk
desk actually wants anyway (exposures drift over time), and it's heavy enough
(~500 stocks x ~700 rolling windows each) to make multiprocessing/Dask worth it.
"""
import os

import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from factor_model import FACTOR_COLS, RF_COL, _prep
from factors import load_factors
from fetch_returns import load_returns

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
ROLLING_LATEST_PATH = os.path.join(DATA_DIR, "rolling_betas_latest.parquet")

WINDOW = 252


def rolling_betas_one(ticker_frame: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame | None:
    """ticker_frame: just [ticker_returns, *FACTOR_COLS, RF_COL] for one stock,
    not the full universe -- keeps each task's payload small (~700 rows x 6
    cols) instead of broadcasting all 503 columns to every worker."""
    df = ticker_frame.dropna()
    if len(df) < window + 20:
        return None
    ticker_col = df.columns[0]
    y = df[ticker_col] - df[RF_COL]
    X = sm.add_constant(df[FACTOR_COLS])
    res = RollingOLS(y, X, window=window).fit()
    return res.params.dropna()


def get_aligned_data():
    returns = load_returns()
    factors = load_factors()
    aligned = _prep(returns, factors)
    tickers = [t for t in returns.columns if t != "SPY"]
    return tickers, aligned


def build_per_ticker_frames(tickers, aligned) -> dict[str, pd.DataFrame]:
    """Slice the wide `aligned` matrix down to one small frame per ticker --
    this is the payload that actually gets shipped to worker processes."""
    cols = FACTOR_COLS + [RF_COL]
    return {t: aligned[[t] + cols] for t in tickers}


def latest_betas_for(ticker: str, ticker_frame: pd.DataFrame) -> dict | None:
    params = rolling_betas_one(ticker_frame)
    if params is None or params.empty:
        return None
    latest = params.iloc[-1]
    return {"ticker": ticker, "as_of": params.index[-1], **latest.to_dict()}


if __name__ == "__main__":
    tickers, aligned = get_aligned_data()
    frames = build_per_ticker_frames(tickers, aligned)
    rows = [r for r in (latest_betas_for(t, frames[t]) for t in tickers) if r]
    out = pd.DataFrame(rows).set_index("ticker")
    out.to_parquet(ROLLING_LATEST_PATH)
    print(out.describe())
    print(f"\n{len(out)} stocks with rolling betas as of {out['as_of'].max()}")
