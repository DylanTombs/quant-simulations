"""Shared dark plotting theme."""

import matplotlib.pyplot as plt

BACKGROUND = "#05060a"
UP, DOWN = "#00e5a0", "#ff3b5c"


def apply_style() -> None:
    """Switch matplotlib to the project's dark, monospace theme."""
    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "axes.edgecolor": "#2a2d36",
            "grid.color": "#16181f",
            "font.family": "monospace",
            "font.size": 9,
        }
    )
