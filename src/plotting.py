"""Shared plotting style and helpers."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

STYLE = {
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
}
plt.rcParams.update(STYLE)

DIRS = np.arange(0, 360, 45)


def dir_color(deg):
    return plt.cm.hsv((np.asarray(deg) % 360) / 360.0 * 0.92)


def direction_key(ax, size=0.22, loc=(0.76, 0.74)):
    """Small inset compass showing the direction -> colour mapping."""
    ins = ax.inset_axes([loc[0], loc[1], size, size])
    for d in DIRS:
        r = np.deg2rad(d)
        ins.plot([0, np.cos(r)], [0, np.sin(r)], color=dir_color(d), lw=3)
    ins.set_xlim(-1.3, 1.3); ins.set_ylim(-1.3, 1.3); ins.set_aspect("equal"); ins.axis("off")
    return ins


def save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved figures/{name}.png/.pdf")
