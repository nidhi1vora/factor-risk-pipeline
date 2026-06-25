# Scalable Factor Risk Pipeline

A Fama-French/Carhart-style factor risk pipeline across the full S&P 500: per-stock
factor regressions, portfolio-level risk decomposition (factor vs. idiosyncratic),
parallelized bootstrap confidence intervals, automated PDF reporting, and a
FastAPI layer for programmatic access.

## Data and methodology notes (read this first)

- **Universe**: all 503 current S&P 500 constituents + SPY, scraped live from
  Wikipedia (`universe.py`), 3 years of daily closes via a single batched
  `yfinance.download()` call (`fetch_returns.py`) -- this is the real, full
  universe the JD asks for, not a token subset.
- **Factors**: real Fama-French 3 factors (Mkt-RF, SMB, HML) + momentum (Mom),
  downloaded directly from Ken French's data library (`factors.py`). These are
  the actual published factor returns used in academic/practitioner
  Fama-French/Carhart models -- not reconstructed from scratch, which would
  require market-cap and book-value data per stock that's expensive to source
  for 500 names for free.
- **Sector** is handled as a categorical grouping for portfolio-level
  decomposition (`risk_decomposition.py`), not as a time-series regression
  factor -- a sector dummy is constant for any single stock's own return
  history and can't be a regressor there. True Barra-style cross-sectional
  sector factor returns (estimated day-by-day across the whole universe) are
  a meaningfully different, heavier model; this uses the standard
  time-series Fama-French/Carhart approach per stock instead, which is the
  more common practitioner setup for single-name factor exposure.
- A literal ticker named **`RF`** (Regions Financial) exists in the S&P 500
  and collides with the risk-free-rate factor column -- handled by namespacing
  the Fama-French columns (`factor_model.py`).

## What it does

1. [`universe.py`](universe.py) -- live S&P 500 constituent list + GICS sector, from Wikipedia, cached to `data/sp500_universe.csv`.
2. [`fetch_returns.py`](fetch_returns.py) -- batched 3-year daily close download for all 504 tickers via `yfinance`.
3. [`factors.py`](factors.py) -- real daily Fama-French 3 + momentum factors from Ken French's data library.
4. [`factor_model.py`](factor_model.py) -- per-stock OLS: `r_i - RF = a + b1*MktRF + b2*SMB + b3*HML + b4*Mom + e`, for all 503 stocks.
5. [`rolling_exposures.py`](rolling_exposures.py) -- 252-day rolling-window version of the same regression, so exposures can be tracked over time, not just as one static number.
6. [`bootstrap_ci.py`](bootstrap_ci.py) -- 1000-resample bootstrap standard errors on each stock's factor loadings. This is the actual CPU-heavy step.
7. [`risk_decomposition.py`](risk_decomposition.py) -- for any portfolio (weights dict): total annualized variance split into factor risk (via the factor covariance matrix) vs. idiosyncratic risk (stock-specific, assumed uncorrelated post-factor-extraction), plus sector concentration (HHI).
8. [`benchmark.py`](benchmark.py) -- sequential vs. `multiprocessing.Pool` vs. Dask distributed, parallelizing the bootstrap step across the universe. See **Results** for what was actually measured, including a dead end that's left in the writeup on purpose.
9. [`report.py`](report.py) -- ReportLab PDF: factor exposures, risk decomposition, sector weights, threshold breaches (sector concentration > 30%, position HHI > 0.10, |market beta| > 1.5).
10. [`scheduler.py`](scheduler.py) -- APScheduler job that runs the PDF report daily.
11. [`api.py`](api.py) -- FastAPI service: `/factor-loadings/{ticker}`, `/risk-decomposition` (POST a weights dict), `/demo-portfolio`, `/universe`.

## Running it

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt

python universe.py            # cache S&P 500 list (or skip -- cached copy is in data/)
python fetch_returns.py        # 3y daily closes, full universe (~30s)
python factors.py              # Fama-French factors
python factor_model.py         # per-stock regressions -> data/factor_loadings.parquet
python rolling_exposures.py    # rolling betas -> data/rolling_betas_latest.parquet
python risk_decomposition.py   # demo portfolio risk decomposition
python report.py               # one PDF report -> reports/
python benchmark.py            # sequential vs. parallel timing (takes a few minutes)

uvicorn api:app --reload       # FastAPI on :8000
python scheduler.py --now      # run the daily report job once
python scheduler.py            # or run it as a real daily cron (blocks)
```

## Results (measured on this machine, full 503-stock universe)

Per-stock factor regressions (single OLS fit per stock, `factor_model.py`):
mean R² 0.28 across the universe, with the highest market betas concentrated
in high-beta growth/fintech names (COIN, HOOD, CVNA) -- a sanity check that
the regression is recovering something real.

Demo 30-stock portfolio (`risk_decomposition.py`, random draw, seed 7):
factor risk = 92.2% of total variance, idiosyncratic = 7.8%, top sector
weight 25.0% (Health Care), HHI 0.0362.

### Parallelization benchmark -- including the dead end

The first version of `benchmark.py` parallelized the *cheap* single-shot OLS
fit (a few milliseconds per stock). Result: **multiprocessing was slower
than sequential** (0.2-0.5x), and Dask distributed was slower still (0.15x).
Root cause, confirmed by isolating it: on Windows, `multiprocessing` uses
`spawn`, not `fork` -- every worker process re-imports pandas/statsmodels
from scratch, and Dask's distributed scheduler has its own
multi-second cluster-startup cost. For a workload that's already sub-second
per stock, that overhead dominates the actual compute.

Fix: moved the benchmark onto `bootstrap_ci.py` -- 1000 bootstrap refits per
stock for factor-loading standard errors, which is genuinely CPU-bound work
a risk desk would want anyway (uncertainty on exposures, not just point
estimates), and re-measured:

```
Universe: 503 stocks, 22 logical CPUs available, 5 workers used

  sequential:       320.21s   (1.0x baseline)
  multiprocessing:  100.26s   (3.19x)
  dask:              97.40s   (3.29x)
```

`N_WORKERS` is deliberately capped at `cpu_count() // 4` (5, here), not
`cpu_count()` (22): an earlier test oversubscribing workers for the *cheap*
single-shot-OLS workload (8 and 11 workers vs. 4) measured *worse* throughput
than a moderate worker count, because per-worker startup cost is paid once
per worker but doesn't amortize past a certain count for a fixed-size job.
The honest finding here is "parallelism helps once the per-task work is
heavy enough, and the right worker count is a real tuning knob, not always
`cpu_count()`" -- not a blanket "more workers = faster."

## Tests

```bash
pytest tests/ -v
```

Covers: factor regression recovery on synthetic data with known betas,
bootstrap CI point-estimate recovery, risk-decomposition invariants
(variance components non-negative, percentages sum to 1, concentrated
portfolios have higher HHI than diversified ones), and the FastAPI endpoints
via `TestClient`.

## Known limitations

- Ken French's factor data lags by ~1-2 months (it's a real academic data
  feed with its own publication cadence), so the most recent ~month of price
  history doesn't have a matching factor return yet and gets dropped by the
  inner join in `factor_model.py`.
- Sector is a static GICS label from today's Wikipedia page, not a
  point-in-time historical sector (S&P 500 membership and GICS
  classifications change over the 3-year window).
- `bootstrap_ci.py`'s bootstrap resamples i.i.d. across days, which ignores
  serial correlation in daily returns -- fine for an order-of-magnitude
  standard error, not a substitute for a block bootstrap if you need
  publication-grade inference.
