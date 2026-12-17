"""Rolling correlation heatmap stepping through every regime."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

from quantsims.correlation import avg_pairwise, first_pc_share, window_corr


def animate_corr(returns: pd.DataFrame, window: int = 120, stride: int = 5) -> FuncAnimation:
    days = returns.index[window - 1 :: stride]
    k = returns.shape[1]
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.1)
    img = ax.imshow(np.eye(k), cmap="inferno", vmin=-1, vmax=1)
    labels = [
        [ax.text(j, i, "", ha="center", va="center", fontsize=8) for j in range(k)]
        for i in range(k)
    ]
    ax.set_xticks(range(k), returns.columns, rotation=45)
    ax.set_yticks(range(k), returns.columns)
    title = ax.set_title("", loc="left")

    def update(f: int):
        day = days[f]
        corr = window_corr(returns, day, window)
        img.set_data(corr)
        for i in range(k):
            for j in range(k):
                labels[i][j].set_text(f"{corr[i, j]:.2f}")
                labels[i][j].set_color("black" if corr[i, j] > 0.4 else "white")
        title.set_text(
            f"rolling {window}-day correlation  |  day {returns.index.get_loc(day) + 1}  |  "
            f"avg pairwise {avg_pairwise(corr):+.3f}  |  PC1 {first_pc_share(corr):.0%}"
        )
        return [img]

    return FuncAnimation(fig, update, frames=len(days))
