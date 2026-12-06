"""Draw 64 x 64 shoe images like plot_shoe() in app.R (matplotlib)."""
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from core.pca_core import IMAGE_SIDE

SIGNED_CMAP = LinearSegmentedColormap.from_list("bwr_r", ["#245A9C", "#FFFFFF", "#C64342"], N=201)


def _to_matrix(vector):
    # R: matrix(vector, 64, 64) is filled column by column; row 1 is drawn at the top
    return np.asarray(vector, float).reshape(IMAGE_SIDE, IMAGE_SIDE, order="F")


def draw(ax, vector, title="", signed=False, bottom="", title_col="black", bound=None):
    m = _to_matrix(vector)
    if signed:
        if bound is None:
            bound = np.max(np.abs(m))
        if not np.isfinite(bound) or bound == 0:
            bound = 1
        ax.imshow(m, cmap=SIGNED_CMAP, vmin=-bound, vmax=bound, interpolation="nearest")
    else:
        ax.imshow(m, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color=title_col, pad=4)
    if bottom:
        ax.set_xlabel(bottom, fontsize=10, labelpad=4)


def shoe_row(panels, height=2.6, width_per=2.4):
    """panels: list of dicts with the arguments of draw(). Returns PNG bytes."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(width_per * n, height), dpi=110)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, panels):
        draw(ax, **p)
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return buf.getvalue()
