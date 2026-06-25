"""Bootstrap confidence intervals on each stock's factor-loading estimates:
resample residuals/observations N times, refit OLS, take the std of the
resampled betas as a standard error. This is the actual CPU-heavy step in the
pipeline -- a single full-sample OLS per stock runs in milliseconds (see
factor_model.py), too cheap to show any real parallel speedup. 1000
bootstrap refits per stock is heavy enough that process-spawn overhead on
Windows stops dominating, which is what benchmark.py measures honestly.
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from factor_model import FACTOR_COLS, RF_COL

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
N_BOOTSTRAP = 1000


def bootstrap_betas(ticker: str, ticker_frame: pd.DataFrame, n_bootstrap: int = N_BOOTSTRAP):
    """ticker_frame: [ticker_returns, *FACTOR_COLS, RF_COL] for one stock only."""
    df = ticker_frame.dropna()
    if len(df) < 100:
        return None
    ticker_col = df.columns[0]
    y = (df[ticker_col] - df[RF_COL]).to_numpy()
    X = sm.add_constant(df[FACTOR_COLS]).to_numpy()
    n = len(y)

    rng = np.random.default_rng(abs(hash(ticker)) % (2 ** 32))
    point_estimate = sm.OLS(y, X).fit().params
    betas = np.empty((n_bootstrap, X.shape[1]))
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        betas[i] = sm.OLS(y[idx], X[idx]).fit().params

    cols = ["const"] + FACTOR_COLS
    return {
        "ticker": ticker,
        **{f"beta_{c}": point_estimate[j] for j, c in enumerate(cols)},
        **{f"se_{c}": betas[:, j].std() for j, c in enumerate(cols)},
    }
