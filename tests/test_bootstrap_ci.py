import numpy as np
import pandas as pd

from bootstrap_ci import bootstrap_betas
from factor_model import FACTOR_COLS, RF_COL


def test_bootstrap_betas_recovers_point_estimate_roughly():
    rng = np.random.default_rng(0)
    n = 400
    factors = {c: rng.normal(0, 0.01, n) for c in FACTOR_COLS}
    factors[RF_COL] = np.full(n, 0.0001)
    true_beta = 1.0
    noise = rng.normal(0, 0.002, n)
    excess = factors[FACTOR_COLS[0]] * true_beta + noise
    frame = pd.DataFrame(factors)
    frame.insert(0, "SYN", excess + factors[RF_COL])

    result = bootstrap_betas("SYN", frame, n_bootstrap=200)
    assert result is not None
    assert abs(result[f"beta_{FACTOR_COLS[0]}"] - true_beta) < 0.1
    assert result[f"se_{FACTOR_COLS[0]}"] > 0


def test_bootstrap_betas_returns_none_for_too_little_data():
    frame = pd.DataFrame({
        "SYN": [0.01] * 10,
        **{c: [0.0] * 10 for c in FACTOR_COLS},
        RF_COL: [0.0001] * 10,
    })
    assert bootstrap_betas("SYN", frame, n_bootstrap=50) is None
