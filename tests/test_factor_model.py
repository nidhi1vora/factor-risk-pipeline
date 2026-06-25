import numpy as np
import pandas as pd
import statsmodels.api as sm

from factor_model import FACTOR_COLS, RF_COL, regress_one


def test_regress_one_recovers_known_betas_on_synthetic_data():
    rng = np.random.default_rng(0)
    n = 500
    factors = pd.DataFrame({
        "FF_Mkt-RF": rng.normal(0, 0.01, n),
        "FF_SMB": rng.normal(0, 0.01, n),
        "FF_HML": rng.normal(0, 0.01, n),
        "FF_Mom": rng.normal(0, 0.01, n),
        "FF_RF": np.full(n, 0.0001),
    })
    true_betas = {"FF_Mkt-RF": 1.2, "FF_SMB": -0.3, "FF_HML": 0.5, "FF_Mom": 0.1}
    noise = rng.normal(0, 0.001, n)
    excess = sum(factors[c] * b for c, b in true_betas.items()) + noise
    aligned = factors.copy()
    aligned["SYN"] = excess + factors["FF_RF"]

    result = regress_one("SYN", aligned)
    for c, b in true_betas.items():
        assert abs(result[f"beta_{c}"] - b) < 0.05
    assert result["r_squared"] > 0.9


def test_regress_one_handles_insufficient_data():
    aligned = pd.DataFrame({
        "TINY": [0.01, 0.02],
        "FF_Mkt-RF": [0.01, 0.01],
        "FF_SMB": [0.0, 0.0],
        "FF_HML": [0.0, 0.0],
        "FF_Mom": [0.0, 0.0],
        "FF_RF": [0.0001, 0.0001],
    })
    result = regress_one("TINY", aligned)
    assert result["n_obs"] == 2
    assert np.isnan(result["r_squared"])
