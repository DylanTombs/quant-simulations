"""Monte Carlo pricing of a European call under geometric Brownian motion.

Paths follow the risk-neutral GBM
    S_{t+dt} = S_t * exp((r - sigma^2 / 2) dt + sigma sqrt(dt) Z),   Z ~ N(0, 1),
and the price is the discounted mean payoff, checked against Black-Scholes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Market:
    """Contract and market parameters. Rates and volatility are annualised."""

    S0: float = 100.0
    K: float = 105.0
    r: float = 0.05
    sigma: float = 0.29
    T: float = 1.0
    steps: int = 252

    def __post_init__(self) -> None:
        if self.S0 <= 0 or self.K <= 0:
            raise ValueError("spot S0 and strike K must be positive")
        if self.sigma <= 0 or self.T <= 0:
            raise ValueError("volatility sigma and expiry T must be positive")
        if self.steps < 1:
            raise ValueError("steps must be at least 1")


@dataclass(frozen=True)
class Estimate:
    """A Monte Carlo price with its standard error."""

    price: float
    stderr: float

    def confidence_interval(self, z: float = 1.96) -> tuple[float, float]:
        return self.price - z * self.stderr, self.price + z * self.stderr


def simulate_gbm(
    m: Market, n_paths: int, antithetic: bool = True, seed: int | None = 42
) -> np.ndarray:
    """Risk-neutral GBM paths, shape (n_paths, steps).

    With ``antithetic`` the second half of the paths reuses the negated shocks
    of the first half, which cancels much of the sampling noise.
    """
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even when antithetic=True")
    rng = np.random.default_rng(seed)
    dt = m.T / m.steps
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal((half, m.steps))
    shocks = np.concatenate([z, -z]) if antithetic else z
    log_increments = (m.r - 0.5 * m.sigma**2) * dt + m.sigma * np.sqrt(dt) * shocks
    return m.S0 * np.exp(np.cumsum(log_increments, axis=1))


def black_scholes_call(m: Market) -> float:
    """Closed-form price of a European call."""
    vol_t = m.sigma * np.sqrt(m.T)
    d1 = (np.log(m.S0 / m.K) + (m.r + 0.5 * m.sigma**2) * m.T) / vol_t
    d2 = d1 - vol_t
    return float(m.S0 * norm.cdf(d1) - m.K * np.exp(-m.r * m.T) * norm.cdf(d2))


def mc_call(m: Market, paths: np.ndarray, control_variate: bool = True) -> Estimate:
    """Discounted mean payoff of a call, optionally with the terminal price as control.

    The control is X = e^{-rT} S_T, whose risk-neutral mean is exactly S0, so
    payoff - beta (X - S0) is unbiased with lower variance.
    """
    if paths.ndim != 2 or len(paths) < 2:
        raise ValueError("paths must be a 2D array with at least two paths")
    disc = np.exp(-m.r * m.T)
    terminal = paths[:, -1]
    payoff = disc * np.maximum(terminal - m.K, 0.0)
    if control_variate:
        x = disc * terminal
        beta = np.cov(payoff, x)[0, 1] / x.var(ddof=1)
        payoff = payoff - beta * (x - m.S0)
    return Estimate(float(payoff.mean()), float(payoff.std(ddof=1) / np.sqrt(len(payoff))))
