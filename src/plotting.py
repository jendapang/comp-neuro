"""Shared plotting style and helpers."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

# FIG_SCALE > 1 renders talk versions (bigger text, no suptitles) into figures/talk/
SCALE = float(os.environ.get("FIG_SCALE", "1"))
TALK = SCALE != 1.0


def fs(size):
    """Scale an explicit font size for talk figures."""
    return size * SCALE


STYLE = {
    "font.size": fs(14), "axes.titlesize": fs(15), "axes.labelsize": fs(14),
    "xtick.labelsize": fs(12), "ytick.labelsize": fs(12), "legend.fontsize": fs(12),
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


def T(report, talk):
    """Pick the report label or the shorter talk label."""
    return talk if TALK else report


def suptitle(fig, text, **kw):
    """Figure title for the report; omitted in talk versions (the slide has its own title)."""
    if not TALK:
        fig.suptitle(text, **kw)


def save(fig, name):
    out = C.FIG_DIR / "talk" if TALK else C.FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved {out.relative_to(C.ROOT)}/{name}.png/.pdf")
