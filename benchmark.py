"""Benchmarks bootstrap factor-loading confidence intervals (bootstrap_ci.py)
sequential vs. multiprocessing.Pool vs. Dask, across the full S&P 500
universe, and reports the real measured wall-clock speedup.

First attempt parallelized the cheap single-shot OLS regression
(factor_model.py) -- each task ran in milliseconds, so on Windows (spawn, not
fork) process-startup overhead -- every worker re-imports pandas/statsmodels
from scratch -- dominated and made "parallel" slower than sequential. Bumped
the per-task workload up to 1000 bootstrap refits per stock (bootstrap_ci.py),
which is genuinely CPU-bound work a risk desk would actually want (confidence
intervals on factor exposures), and re-measured. That's also why n_workers is
capped well below cpu_count(): oversubscribing workers for this workload was
measured to be *slower* than a moderate worker count (see README).
"""
import multiprocessing as mp
import time

from dask.distributed import Client

from bootstrap_ci import bootstrap_betas
from rolling_exposures import build_per_ticker_frames, get_aligned_data

N_WORKERS = max(2, mp.cpu_count() // 4)


def run_sequential(tickers, frames):
    t0 = time.time()
    rows = [r for r in (bootstrap_betas(t, frames[t]) for t in tickers) if r]
    return rows, time.time() - t0


_WORKER_FRAMES = None


def _init_worker(frames):
    global _WORKER_FRAMES
    _WORKER_FRAMES = frames


def _worker_task(ticker):
    return bootstrap_betas(ticker, _WORKER_FRAMES[ticker])


def run_multiprocessing(tickers, frames, n_workers=N_WORKERS):
    chunksize = max(1, len(tickers) // (n_workers * 4))
    t0 = time.time()
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(frames,)) as pool:
        results = pool.map(_worker_task, tickers, chunksize=chunksize)
    rows = [r for r in results if r]
    return rows, time.time() - t0


def run_dask(tickers, frames, n_workers=N_WORKERS):
    t0 = time.time()
    client = Client(n_workers=n_workers, threads_per_worker=1, processes=True,
                     silence_logs=False, dashboard_address=None)
    try:
        futures = [client.submit(bootstrap_betas, t, frames[t]) for t in tickers]
        results = client.gather(futures)
    finally:
        client.close()
    rows = [r for r in results if r]
    return rows, time.time() - t0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="cap universe size for a faster run")
    args = parser.parse_args()

    tickers, aligned = get_aligned_data()
    if args.limit:
        tickers = tickers[:args.limit]
    frames = build_per_ticker_frames(tickers, aligned)
    n_cpus = mp.cpu_count()
    print(f"Universe: {len(tickers)} stocks, {n_cpus} logical CPUs available, "
          f"using {N_WORKERS} workers for parallel runs\n")

    print("Running sequential...")
    rows_seq, t_seq = run_sequential(tickers, frames)
    print(f"  sequential:       {t_seq:.2f}s  ({len(rows_seq)} stocks)")

    print("Running multiprocessing.Pool...")
    rows_mp, t_mp = run_multiprocessing(tickers, frames)
    print(f"  multiprocessing:  {t_mp:.2f}s  ({len(rows_mp)} stocks)  "
          f"speedup: {t_seq / t_mp:.2f}x")

    print("Running Dask distributed (local cluster)...")
    rows_dask, t_dask = run_dask(tickers, frames)
    print(f"  dask:             {t_dask:.2f}s  ({len(rows_dask)} stocks)  "
          f"speedup: {t_seq / t_dask:.2f}x")

    print(f"\nSummary ({n_cpus} CPUs, {N_WORKERS} workers used):")
    print(f"  sequential:      {t_seq:.2f}s  (1.0x baseline)")
    print(f"  multiprocessing: {t_mp:.2f}s  ({t_seq / t_mp:.2f}x)")
    print(f"  dask:            {t_dask:.2f}s  ({t_seq / t_dask:.2f}x)")
