import numpy as np
import pytest

from quantsims.option_pricing import Market, black_scholes_call, mc_call, simulate_gbm


def test_black_scholes_matches_known_value():
    # S=100, K=100, r=5%, sigma=20%, T=1 is a textbook case: 10.4506
    m = Market(S0=100, K=100, r=0.05, sigma=0.2, T=1)
    assert black_scholes_call(m) == pytest.approx(10.4506, abs=1e-4)


def test_paths_have_expected_shape_and_are_positive():
    m = Market(steps=50)
    paths = simulate_gbm(m, n_paths=100)
    assert paths.shape == (100, 50)
    assert (paths > 0).all()


def test_antithetic_halves_mirror_each_other():
    m = Market(steps=20)
    paths = simulate_gbm(m, n_paths=10)
    log_a, log_b = np.log(paths[:5] / m.S0), np.log(paths[5:] / m.S0)
    drift = (m.r - 0.5 * m.sigma**2) * (m.T / m.steps) * np.arange(1, m.steps + 1)
    np.testing.assert_allclose(log_a - drift, -(log_b - drift))


def test_seed_makes_paths_reproducible():
    m = Market(steps=10)
    np.testing.assert_array_equal(simulate_gbm(m, 20, seed=3), simulate_gbm(m, 20, seed=3))


@pytest.mark.parametrize("control_variate", [False, True])
def test_mc_price_within_three_standard_errors_of_black_scholes(control_variate):
    m = Market()
    est = mc_call(m, simulate_gbm(m, 40_000), control_variate=control_variate)
    assert abs(est.price - black_scholes_call(m)) < 3 * est.stderr


def test_control_variate_reduces_standard_error():
    m = Market()
    paths = simulate_gbm(m, 20_000)
    assert mc_call(m, paths, True).stderr < mc_call(m, paths, False).stderr


def test_confidence_interval_is_symmetric():
    m = Market()
    est = mc_call(m, simulate_gbm(m, 2_000))
    lo, hi = est.confidence_interval()
    assert lo < est.price < hi
    assert est.price - lo == pytest.approx(hi - est.price)


@pytest.mark.parametrize("kwargs", [{"S0": 0}, {"K": -1}, {"sigma": 0}, {"T": 0}, {"steps": 0}])
def test_market_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        Market(**kwargs)


def test_simulate_rejects_odd_antithetic_count_and_tiny_runs():
    with pytest.raises(ValueError):
        simulate_gbm(Market(), 11)
    with pytest.raises(ValueError):
        simulate_gbm(Market(), 1, antithetic=False)


def test_mc_call_rejects_bad_paths():
    with pytest.raises(ValueError):
        mc_call(Market(), np.ones(5))
