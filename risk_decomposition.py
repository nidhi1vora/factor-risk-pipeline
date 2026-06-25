"""Portfolio-level risk decomposition on top of the per-stock factor loadings:
total variance -> factor risk (market + style factors, via the factor
covariance matrix) vs. idiosyncratic risk (stock-specific, assumed
uncorrelated across names -- the standard simplifying assumption once you've
already pulled out common factors). Plus sector concentration via HHI.
"""
import numpy as np
import pandas as pd

from factor_model import FACTOR_COLS, load_loadings
from factors import load_factors
from universe import get_universe

TRADING_DAYS = 252


def build_demo_portfolio(n: int = 30, seed: int = 7) -> dict:
    """A non-curated sample portfolio: n random S&P 500 names, random weights
    summing to 1. Stands in for "any given portfolio" the JD's decomposition
    step is meant to handle."""
    loadings = load_loadings().dropna()
    rng = np.random.default_rng(seed)
    tickers = rng.choice(loadings.index.to_numpy(), size=min(n, len(loadings)), replace=False)
    raw_weights = rng.uniform(0.5, 1.5, size=len(tickers))
    weights = raw_weights / raw_weights.sum()
    return dict(zip(tickers, weights))


def decompose_risk(weights: dict) -> dict:
    loadings = load_loadings()
    factors = load_factors().rename(columns={c: f"FF_{c}" for c in load_factors().columns})
    factor_cov = factors[FACTOR_COLS].cov() * TRADING_DAYS  # annualize

    w = pd.Series(weights)
    loadings = loadings.reindex(w.index).dropna()
    w = w.reindex(loadings.index)
    w = w / w.sum()  # renormalize after dropping any unmatched names

    betas = loadings[[f"beta_{c}" for c in FACTOR_COLS]]
    betas.columns = FACTOR_COLS
    port_betas = (betas.T @ w)  # portfolio-level factor exposures

    factor_var = float(port_betas.T @ factor_cov.values @ port_betas.values)

    # Approximate single-factor contributions (ignoring cross-factor covariance),
    # useful for the interpretable bar chart -- doesn't sum exactly to factor_var
    # when factors are correlated, which is flagged in the report, not hidden.
    factor_contrib = {
        c: float(port_betas[c] ** 2 * factor_cov.loc[c, c]) for c in FACTOR_COLS
    }

    idio_var = float((w ** 2 * loadings["resid_var"] * TRADING_DAYS).sum())
    total_var = factor_var + idio_var

    universe = get_universe().set_index("ticker")
    sectors = universe["sector"].reindex(w.index)
    sector_weights = w.groupby(sectors).sum().sort_values(ascending=False)
    hhi = float((w ** 2).sum())  # Herfindahl-Hirschman index on position weights

    return {
        "n_positions": len(w),
        "portfolio_betas": port_betas.to_dict(),
        "total_variance": total_var,
        "factor_variance": factor_var,
        "idio_variance": idio_var,
        "pct_factor": factor_var / total_var if total_var else float("nan"),
        "pct_idio": idio_var / total_var if total_var else float("nan"),
        "factor_contributions": factor_contrib,
        "sector_weights": sector_weights.to_dict(),
        "hhi": hhi,
        "top_sector_weight": float(sector_weights.iloc[0]) if len(sector_weights) else float("nan"),
    }


if __name__ == "__main__":
    weights = build_demo_portfolio()
    res = decompose_risk(weights)
    print(f"Demo portfolio: {res['n_positions']} positions")
    print(f"\nPortfolio factor exposures (betas):")
    for k, v in res["portfolio_betas"].items():
        print(f"  {k}: {v:.3f}")
    print(f"\nAnnualized total variance: {res['total_variance']:.6f}  "
          f"(vol: {np.sqrt(res['total_variance']):.2%})")
    print(f"  Factor risk:        {res['pct_factor']:.1%} of variance")
    print(f"  Idiosyncratic risk: {res['pct_idio']:.1%} of variance")
    print(f"\nApprox. single-factor variance contributions:")
    for k, v in res["factor_contributions"].items():
        print(f"  {k}: {v:.6f}")
    print(f"\nSector weights:")
    for k, v in res["sector_weights"].items():
        print(f"  {k}: {v:.1%}")
    print(f"\nConcentration (HHI): {res['hhi']:.4f}  "
          f"(top sector: {res['top_sector_weight']:.1%})")
