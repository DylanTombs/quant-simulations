import numpy as np
import pytest

from quantsims.correlation import (
    asset_names,
    avg_pairwise,
    first_pc_share,
    rolling_stats,
    simulate_factor_returns,
    window_corr,
)


@pytest.fixture
def returns():
    return simulate_factor_returns(n_days=400, n_assets=6, regime_len=100)


def test_returns_shape_and_names(returns):
    assert returns.shape == (400, 6)
    assert list(returns.columns) == asset_names(6)
    assert all(name.startswith("SYN") for name in returns.columns)


def test_window_corr_is_symmetric_with_unit_diagonal(returns):
    corr = window_corr(returns, returns.index[150], 120)
    np.testing.assert_allclose(corr, corr.T)
    np.testing.assert_allclose(np.diag(corr), 1.0)
    assert (np.abs(corr) <= 1 + 1e-12).all()


def test_avg_pairwise_and_pc1_on_known_matrices():
    identity = np.eye(4)
    assert avg_pairwise(identity) == 0
    assert first_pc_share(identity) == pytest.approx(0.25)
    ones = np.ones((4, 4))
    assert avg_pairwise(ones) == 1
    assert first_pc_share(ones) == pytest.approx(1.0)


def test_rolling_stats_are_bounded(returns):
    stats = rolling_stats(returns, window=60, stride=20)
    assert len(stats) == len(returns.index[59::20])
    assert stats["pc1_share"].between(0, 1).all()
    assert stats["avg_pairwise"].between(-1, 1).all()


def test_regimes_change_the_correlation_structure():
    r = simulate_factor_returns(n_days=500, n_assets=8, regime_len=250, idio_vol=0.3)
    first = window_corr(r, r.index[249], 200)
    second = window_corr(r, r.index[499], 200)
    assert np.abs(first - second).max() > 0.3


@pytest.mark.parametrize("kwargs", [{"n_days": 0}, {"n_assets": 1}, {"regime_len": 0}])
def test_rejects_bad_sizes(kwargs):
    with pytest.raises(ValueError):
        simulate_factor_returns(**kwargs)


def test_window_must_hold_two_days(returns):
    with pytest.raises(ValueError):
        window_corr(returns, returns.index[10], 1)
