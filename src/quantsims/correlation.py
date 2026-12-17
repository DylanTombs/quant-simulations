"""Rolling correlation of synthetic asset returns from a regime-switching factor model.

Daily returns are r_t = L_t^T f_t + e_t with factors f_t ~ N(0, I) and
idiosyncratic noise e_t; the loadings L_t are redrawn every ``regime_len`` days,
so the correlation structure shifts abruptly between regimes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def asset_names(n: int) -> list[str]:
    return [f"SYN{i:02d}" for i in range(1, n + 1)]


def simulate_factor_returns(
    n_days: int = 1500,
    n_assets: int = 12,
    n_factors: int = 3,
    regime_len: int = 250,
    idio_vol: float = 0.9,
    seed: int = 7,
) -> pd.DataFrame:
    """Simulated daily returns, one column per synthetic asset."""
    if min(n_days, n_assets, n_factors, regime_len) < 1:
        raise ValueError("sizes must be positive")
    if n_assets < 2:
        raise ValueError("need at least two assets to correlate")
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n_days, n_factors))
    n_regimes = int(np.ceil(n_days / regime_len))
    regime_loadings = rng.normal(size=(n_regimes, n_factors, n_assets))
    loadings = np.repeat(regime_loadings, regime_len, axis=0)[:n_days]
    noise = rng.normal(scale=idio_vol, size=(n_days, n_assets))
    returns = np.einsum("tf,tfk->tk", factors, loadings) + noise
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    return pd.DataFrame(returns * 0.01, index=dates, columns=asset_names(n_assets))


def window_corr(returns: pd.DataFrame, end: pd.Timestamp, window: int) -> np.ndarray:
    """Correlation matrix of the ``window`` days up to and including ``end``."""
    if window < 2:
        raise ValueError("window must be at least 2")
    return np.corrcoef(returns.loc[:end].tail(window).to_numpy().T)


def avg_pairwise(corr: np.ndarray) -> float:
    """Mean of the off-diagonal correlations."""
    return float(corr[np.triu_indices_from(corr, k=1)].mean())


def first_pc_share(corr: np.ndarray) -> float:
    """Fraction of total variance explained by the first principal component."""
    eig = np.linalg.eigvalsh(corr)
    return float(eig[-1] / eig.sum())


def rolling_stats(returns: pd.DataFrame, window: int = 120, stride: int = 5) -> pd.DataFrame:
    """Average pairwise correlation and PC1 share at every ``stride``-th day."""
    days = returns.index[window - 1 :: stride]
    rows = []
    for day in days:
        corr = window_corr(returns, day, window)
        rows.append({"avg_pairwise": avg_pairwise(corr), "pc1_share": first_pc_share(corr)})
    return pd.DataFrame(rows, index=days)
