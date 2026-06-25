"""Per-stock multi-factor regression (Fama-French 3 + momentum, i.e. Carhart 4-factor):

    r_i,t - RF_t = alpha_i + b_mkt*(Mkt-RF)_t + b_smb*SMB_t + b_hml*HML_t + b_mom*Mom_t + e_i,t

Run independently for every stock in the universe; this is what gets
parallelized in benchmark.py. Sector is intentionally not a regressor here --
see factors.py docstring -- it's layered on afterward in risk_decomposition.py.
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from factors import load_factors
from fetch_returns import load_returns

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
LOADINGS_PATH = os.path.join(DATA_DIR, "factor_loadings.parquet")

FACTOR_COLS = ["FF_Mkt-RF", "FF_SMB", "FF_HML", "FF_Mom"]
RF_COL = "FF_RF"


def _prep(returns: pd.DataFrame, factors: pd.DataFrame):
    # Suffix factor columns: the universe includes a ticker literally named "RF"
    # (Regions Financial), which collides with the risk-free-rate factor column.
    factors = factors.rename(columns={c: f"FF_{c}" for c in factors.columns})
    aligned = returns.join(factors, how="inner")
    return aligned


def regress_one(ticker: str, aligned: pd.DataFrame) -> dict:
    df = aligned[[ticker] + FACTOR_COLS + [RF_COL]].dropna()
    if len(df) < 60:  # need a reasonable sample; new IPOs etc. get skipped
        return {"ticker": ticker, "n_obs": len(df), "r_squared": np.nan,
                **{f"beta_{c}": np.nan for c in FACTOR_COLS}, "alpha": np.nan,
                "resid_var": np.nan}

    y = df[ticker] - df[RF_COL]
    X = sm.add_constant(df[FACTOR_COLS])
    model = sm.OLS(y, X).fit()
    out = {"ticker": ticker, "n_obs": len(df), "r_squared": model.rsquared,
           "alpha": model.params["const"], "resid_var": float(model.resid.var())}
    out.update({f"beta_{c}": model.params[c] for c in FACTOR_COLS})
    return out


def run_sequential(tickers: list[str], aligned: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([regress_one(t, aligned) for t in tickers]).set_index("ticker")


def build_loadings(limit: int | None = None) -> pd.DataFrame:
    returns = load_returns()
    factors = load_factors()
    aligned = _prep(returns, factors)
    tickers = [t for t in returns.columns if t != "SPY"]
    if limit:
        tickers = tickers[:limit]
    loadings = run_sequential(tickers, aligned)
    os.makedirs(DATA_DIR, exist_ok=True)
    loadings.to_parquet(LOADINGS_PATH)
    return loadings


def load_loadings() -> pd.DataFrame:
    return pd.read_parquet(LOADINGS_PATH)


if __name__ == "__main__":
    loadings = build_loadings()
    print(loadings.describe())
    print(f"\n{len(loadings)} stocks regressed. Saved to {LOADINGS_PATH}")
    print("\nTop 5 by market beta:")
    print(loadings.sort_values("beta_FF_Mkt-RF", ascending=False).head())
