import numpy as np

from risk_decomposition import build_demo_portfolio, decompose_risk


def test_demo_portfolio_weights_sum_to_one():
    w = build_demo_portfolio(n=20, seed=1)
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_decompose_risk_variance_components_are_nonnegative():
    w = build_demo_portfolio(n=20, seed=1)
    res = decompose_risk(w)
    assert res["factor_variance"] >= 0
    assert res["idio_variance"] >= 0
    assert res["total_variance"] >= 0


def test_decompose_risk_pct_sums_to_one():
    w = build_demo_portfolio(n=20, seed=2)
    res = decompose_risk(w)
    assert abs(res["pct_factor"] + res["pct_idio"] - 1.0) < 1e-9


def test_decompose_risk_concentrated_portfolio_has_higher_hhi():
    concentrated = build_demo_portfolio(n=5, seed=3)
    diversified = build_demo_portfolio(n=100, seed=3)
    res_c = decompose_risk(concentrated)
    res_d = decompose_risk(diversified)
    assert res_c["hhi"] > res_d["hhi"]
