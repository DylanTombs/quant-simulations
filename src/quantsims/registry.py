"""Every simulation the CLI can render, keyed by name."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from matplotlib.animation import FuncAnimation

from quantsims import backtest, correlation, option_pricing
from quantsims.animate.backtest import animate_bars
from quantsims.animate.correlation import animate_corr
from quantsims.animate.option_pricing import animate_paths


@dataclass(frozen=True)
class Simulation:
    name: str
    title: str
    description: str
    build: Callable[[bool], FuncAnimation]


def _monte_carlo(fast: bool) -> FuncAnimation:
    m = option_pricing.Market(steps=30) if fast else option_pricing.Market()
    paths = option_pricing.simulate_gbm(m, n_paths=200 if fast else 100_000)
    estimate = option_pricing.mc_call(m, paths)
    bs = option_pricing.black_scholes_call(m)
    if fast:
        return animate_paths(paths, m, estimate, bs, n_show=20, step=10, hold=1)
    return animate_paths(paths, m, estimate, bs)


def _backtest(fast: bool) -> FuncAnimation:
    bars = backtest.synthetic_bars(n=70 if fast else 400)
    result = backtest.crossover_backtest(bars)
    return animate_bars(result, start=67 if fast else 60)


def _correlation(fast: bool) -> FuncAnimation:
    if fast:
        returns = correlation.simulate_factor_returns(n_days=60, n_assets=4, regime_len=20)
        return animate_corr(returns, window=30, stride=10)
    return animate_corr(correlation.simulate_factor_returns())


SIMULATIONS: dict[str, Simulation] = {
    s.name: s
    for s in (
        Simulation(
            "monte-carlo",
            "Monte Carlo option pricing",
            "GBM paths pricing a European call, checked against Black-Scholes",
            _monte_carlo,
        ),
        Simulation(
            "backtest",
            "Moving-average crossover",
            "SMA 9/21 crossover on simulated regime-switching bars",
            _backtest,
        ),
        Simulation(
            "correlation",
            "Rolling correlation regimes",
            "120-day correlation of a 12-asset factor model whose loadings shift",
            _correlation,
        ),
    )
}
