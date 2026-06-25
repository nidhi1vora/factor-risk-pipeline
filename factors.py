"""Real Fama-French daily factors (Mkt-RF, SMB, HML, RF) + momentum (Mom),
pulled directly from Ken French's data library. These are the same factor
returns used in academic and practitioner Fama-French/Carhart models -- not
reconstructed from scratch, since that requires market-cap/book-value data
per stock that yfinance doesn't expose cheaply for 500 names.

Sector is handled separately (see risk_decomposition.py) as a categorical
grouping rather than a time-series regression factor, since a sector dummy is
constant for any single stock's own time series and can't be a regressor there.
"""
import io
import os
import zipfile

import pandas as pd
import requests

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FACTORS_PATH = os.path.join(DATA_DIR, "ff_factors.parquet")

FF3_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"


def _download_csv_from_zip(url: str) -> str:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(resp.content))
    return z.read(z.namelist()[0]).decode("utf-8")


def _parse_ff_csv(raw: str) -> pd.DataFrame:
    lines = raw.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(","))
    end = next((i for i, l in enumerate(lines[start + 1:], start + 1)
                if not l.strip() or not l.strip()[0].isdigit()), len(lines))
    csv_block = "\n".join(lines[start:end])
    df = pd.read_csv(io.StringIO(csv_block), index_col=0)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df / 100.0  # FF data is in percent


def fetch_factors(force_refresh: bool = False) -> pd.DataFrame:
    if not force_refresh and os.path.exists(FACTORS_PATH):
        return pd.read_parquet(FACTORS_PATH)

    ff3 = _parse_ff_csv(_download_csv_from_zip(FF3_URL))
    mom = _parse_ff_csv(_download_csv_from_zip(MOM_URL))
    mom.columns = [c.strip() for c in mom.columns]
    factors = ff3.join(mom, how="inner")
    factors.columns = [c.strip() for c in factors.columns]

    os.makedirs(DATA_DIR, exist_ok=True)
    factors.to_parquet(FACTORS_PATH)
    return factors


def load_factors() -> pd.DataFrame:
    return fetch_factors()


if __name__ == "__main__":
    f = fetch_factors(force_refresh=True)
    print(f.tail())
    print(f"\n{len(f)} days of factor data, {f.index.min().date()} to {f.index.max().date()}")
