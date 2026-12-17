"""Synthetic OHLCV bars and a moving-average crossover backtest.

The bars are simulated, not market data: log returns are drift * regime + vol * Z,
where the regime flips between up and down every 50 bars.
The strategy is long when SMA(fast) > SMA(slow), entered on the next bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SYMBOL = "SYNTH"
REGIME_LENGTH = 50


@dataclass(frozen=True)
class BacktestResult:
    frame: pd.DataFrame
    sharpe: float
    fast: int
    slow: int


def synthetic_bars(
    n: int = 400,
    s0: float = 100.0,
    drift: float = 0.0015,
    vol: float = 0.018,
    seed: int = 11,
) -> pd.DataFrame:
    """Hourly OHLCV bars from a regime-switching random walk."""
    if n < 2:
        raise ValueError("n must be at least 2")
    if s0 <= 0 or vol <= 0:
        raise ValueError("s0 and vol must be positive")
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.choice([-1, 1], n // REGIME_LENGTH + 1), REGIME_LENGTH)[:n]
    close = s0 * np.exp(np.cumsum(drift * regime + vol * rng.standard_normal(n)))
    open_ = np.r_[s0, close[:-1]]
    wick = np.abs(rng.normal(0, vol / 2, (2, n)))
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + wick[0]),
            "low": np.minimum(open_, close) * (1 - wick[1]),
            "close": close,
            "volume": rng.gamma(2.0, 1.0, n) * (1 + 3 * np.abs(close / open_ - 1) / vol),
        },
        index=pd.date_range("2026-01-05", periods=n, freq="h"),
    )


def crossover_backtest(
    bars: pd.DataFrame,
    fast: int = 9,
    slow: int = 21,
    trend: int = 50,
    fee: float = 0.0005,
    periods_per_year: int = 24 * 365,
) -> BacktestResult:
    """Long/flat SMA crossover with a proportional fee on every change of position.

    Returns a new frame with the moving averages, position, per-bar strategy
    return and equity curve; the input frame is left untouched.
    """
    if not 0 < fast < slow:
        raise ValueError("need 0 < fast < slow")
    missing = {"open", "close"} - set(bars.columns)
    if missing:
        raise ValueError(f"bars is missing columns: {sorted(missing)}")
    close = bars["close"]
    smas = {f"sma{w}": close.rolling(w).mean() for w in sorted({fast, slow, trend})}
    signal = (smas[f"sma{fast}"] > smas[f"sma{slow}"]).astype(float)
    position = signal.shift(1).fillna(0.0)
    trades = position.diff().abs().fillna(position.abs())
    strategy = position * close.pct_change().fillna(0.0) - trades * fee
    frame = bars.assign(
        **smas,
        position=position,
        strategy=strategy,
        equity=(1 + strategy).cumprod(),
    )
    std = strategy.std()
    sharpe = float(np.sqrt(periods_per_year) * strategy.mean() / std) if std > 0 else 0.0
    return BacktestResult(frame, sharpe, fast, slow)
