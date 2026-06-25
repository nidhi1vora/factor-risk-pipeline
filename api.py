"""FastAPI service exposing the pipeline's outputs for programmatic querying.
Run with: uvicorn api:app --reload
"""
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from factor_model import load_loadings
from risk_decomposition import build_demo_portfolio, decompose_risk
from universe import get_universe

app = FastAPI(title="Factor Risk Pipeline API",
              description="Query factor loadings, risk decomposition, and VaR for the S&P 500 universe.")


class PortfolioRequest(BaseModel):
    weights: dict[str, float]


@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/universe", "/factor-loadings/{ticker}",
                                            "/factor-loadings", "/risk-decomposition (POST)",
                                            "/demo-portfolio"]}


@app.get("/universe")
def universe(limit: int = 50):
    df = get_universe(limit=limit)
    return df.to_dict(orient="records")


@app.get("/factor-loadings/{ticker}")
def factor_loadings_for(ticker: str):
    loadings = load_loadings()
    ticker = ticker.upper()
    if ticker not in loadings.index:
        raise HTTPException(status_code=404, detail=f"no factor loadings for {ticker}")
    row = loadings.loc[ticker]
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.to_dict().items()}


@app.get("/factor-loadings")
def factor_loadings_all(limit: int = 50):
    loadings = load_loadings().dropna().head(limit)
    return loadings.reset_index().to_dict(orient="records")


@app.get("/demo-portfolio")
def demo_portfolio(n: int = 30, seed: int = 7):
    weights = build_demo_portfolio(n=n, seed=seed)
    return {k: round(v, 6) for k, v in weights.items()}


@app.post("/risk-decomposition")
def risk_decomposition(req: PortfolioRequest):
    if not req.weights:
        raise HTTPException(status_code=400, detail="weights must be non-empty")
    result = decompose_risk(req.weights)
    return result
