"""Animated GBM paths with a terminal-price histogram."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from quantsims.option_pricing import Estimate, Market


def animate_paths(
    paths: np.ndarray,
    m: Market,
    estimate: Estimate,
    black_scholes: float,
    n_show: int = 400,
    step: int = 3,
    hold: int = 25,
) -> FuncAnimation:
    shown = paths[:n_show]
    final = shown[:, -1]
    colours = plt.cm.cool((final - final.min()) / max(np.ptp(final), 1e-12))
    lo, hi = np.percentile(paths, [2.5, 97.5], axis=0)
    mean = paths.mean(0)
    bins = np.linspace(shown.min(), shown.max(), 50)

    fig, (ax, hx) = plt.subplots(
        1,
        2,
        figsize=(13, 6.5),
        sharey=True,
        gridspec_kw={"width_ratios": [4, 1], "wspace": 0.03},
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.09)
    lines = [ax.plot([], [], color=c, lw=0.6, alpha=0.35)[0] for c in colours]
    (mean_line,) = ax.plot([], [], color="white", lw=2, label="mean path")
    (lo_line,) = ax.plot([], [], "--", color="#ff3b5c", lw=1.4, label="95% band")
    (hi_line,) = ax.plot([], [], "--", color="#ff3b5c", lw=1.4)
    ax.axhline(m.K, color="#ffb86c", lw=1, ls=":", label=f"strike K={m.K:.0f}")
    ax.set(
        xlim=(0, m.steps),
        ylim=(shown.min() * 0.95, shown.max() * 1.02),
        xlabel="trading day",
        ylabel="price",
    )
    ax.set_title(
        f"GBM, {len(paths):,} paths  |  MC call {estimate.price:.3f} ± "
        f"{1.96 * estimate.stderr:.3f}  |  Black-Scholes {black_scholes:.3f}",
        loc="left",
    )
    ax.legend(loc="upper left", frameon=False)
    hx.set_xlim(0, 1.05)
    hx.set_xticks([0.5, 1.0])
    hx.set_xlabel("density (scaled)")
    _, _, bars = hx.hist(shown[:, 0], bins=bins, orientation="horizontal", color="#ff2d55")

    def update(frame: int):
        k = min(m.steps, 2 + frame * step)
        x = np.arange(k)
        for line, p in zip(lines, shown, strict=True):
            line.set_data(x, p[:k])
        for line, series in ((mean_line, mean), (lo_line, lo), (hi_line, hi)):
            line.set_data(x, series[:k])
        counts, _ = np.histogram(shown[:, k - 1], bins)
        for bar, c in zip(bars, counts, strict=True):
            bar.set_width(c / max(counts.max(), 1))
        return lines

    return FuncAnimation(fig, update, frames=m.steps // step + hold)
