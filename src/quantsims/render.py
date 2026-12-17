"""Write animations to mp4 with the ffmpeg binary bundled by imageio-ffmpeg."""

from __future__ import annotations

from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation


def save(anim: FuncAnimation, path: str | Path, fps: int = 30, dpi: int = 100) -> Path:
    """Render ``anim`` to an mp4 at ``path`` and close its figure."""
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"output must be an .mp4 file, got {path.name!r}")
    if fps < 1:
        raise ValueError("fps must be at least 1")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=fps, bitrate=8000, extra_args=["-pix_fmt", "yuv420p"])
    try:
        anim.save(path, writer=writer, dpi=dpi)
    except Exception as err:
        raise RuntimeError(f"failed to render {path}: {err}") from err
    finally:
        plt.close(anim._fig)
    return path
