"""Scrolling candlestick chart of the crossover backtest."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from quantsims.backtest import SYMBOL, BacktestResult
from quantsims.style import DOWN, UP

SMA_COLOURS = ("#ffd400", "#00b3ff", "#ff2d75")


def animate_bars(result: BacktestResult, window: int = 90, start: int = 60) -> FuncAnimation:
    df = result.frame
    if start >= len(df):
        raise ValueError("start must be inside the frame")
    sma_cols = [c for c in df.columns if c.startswith("sma")]
    changes = df["position"].diff().fillna(0.0).to_numpy()
    fig = plt.figure(figsize=(15, 8.4))
    ax = fig.add_axes([0.05, 0.28, 0.93, 0.66])
    vx = fig.add_axes([0.05, 0.06, 0.93, 0.19], sharex=ax)

    def update(f: int):
        end = start + f + 1
        lo = max(0, end - window)
        d = df.iloc[lo:end]
        x = np.arange(lo, end)
        col = np.where(d["close"] >= d["open"], UP, DOWN)
        ax.cla()
        vx.cla()
        ax.vlines(x, d["low"], d["high"], color=col, lw=0.9)
        ax.bar(x, d["close"] - d["open"], bottom=d["open"], color=col, width=0.62)
        for name, colour in zip(sma_cols, SMA_COLOURS, strict=False):
            ax.plot(x, d[name], color=colour, lw=1.3, label=f"SMA {name[3:]}")
        entries = x[changes[lo:end] > 0]
        exits = x[changes[lo:end] < 0]
        ax.plot(entries, df["low"].iloc[entries] * 0.99, "^", color=UP, ms=9)
        ax.plot(exits, df["high"].iloc[exits] * 1.01, "v", color=DOWN, ms=9)
        ax.set_xlim(end - window, end + 2)
        ax.grid(True)
        ax.legend(frameon=False, loc="upper left")
        ax.set_title(
            f"{SYMBOL} (simulated) 1h  |  SMA {result.fast}/{result.slow} crossover  |  "
            f"{d.index[-1]:%Y-%m-%d %H:%M}  |  equity {df['equity'].iloc[end - 1]:.3f}  |  "
            f"Sharpe (full run) {result.sharpe:.2f}",
            loc="left",
        )
        vx.bar(x, d["volume"], color=col, width=0.62)
        vx.set_yticks([])
        vx.grid(True)
        return []

    return FuncAnimation(fig, update, frames=len(df) - start)
