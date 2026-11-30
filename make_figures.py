"""Regenerate every figure from cached results (no model fitting).

Usage:  .env/bin/python make_figures.py [fig1 ...]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

from src import data
from src.plotting import DIRS, dir_color, direction_key, save


def fig1():
    d = data.load()
    t, P, dirs = d["t_bins"], d["passive"], d["direction"]
    rates = d["counts"] / (d["bin_ms"] / 1000.0)            # Hz
    conds = [("Active reach", ~P, "aligned to movement onset"),
             ("Passive bump", P, "aligned to bump onset")]

    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(4, 3, width_ratios=[1, 1, 1.15], hspace=0.45, wspace=0.32)

    # choose two example held-in units: most direction-tuned after onset in each condition
    post = (t > 0) & (t < 300)
    def tuning(mask):
        m = np.stack([rates[mask & (dirs == k)][:, post].mean((0, 1)) for k in DIRS])
        return m.std(0)
    hi = ~d["is_heldout"]
    ex = []
    for mask in (P, ~P):
        s = np.where(hi, tuning(mask), -1)
        for u in np.argsort(s)[::-1]:
            if u not in ex:
                ex.append(u); break

    rows = [("|Force| (N)", np.linalg.norm(d["force"], axis=-1)),
            ("Hand speed (cm/s)", np.linalg.norm(d["hand_vel"], axis=-1))] + \
           [(f"Unit {d['unit_ids'][u]} (Hz)", rates[:, :, u]) for u in ex]

    for c, (title, mask, sub) in enumerate(conds):
        for r, (ylabel, X) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            for k in DIRS:
                sel = mask & (dirs == k)
                y = X[sel].mean(0)
                if r >= 2:
                    y = gaussian_filter1d(y, 1.0)
                ax.plot(t, y, color=dir_color(k), lw=2)
            ax.axvline(0, color="k", ls="--", lw=1)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(f"{title}\n({sub}, n={mask.sum()})")
            if r == 3:
                ax.set_xlabel("Time from onset (ms)")
            if r == 0 and c == 1:
                gc = d["go_cue_rel_ms"][P]
                gc = gc[gc < t[-1]]
                ax.plot(gc, np.full_like(gc, ax.get_ylim()[1] * 0.97), "|", color="0.4", ms=8)
                ax.text(t[-1], ax.get_ylim()[1] * 0.85, f"go cue in window\n({len(gc)} trials)",
                        ha="right", va="top", fontsize=11, color="0.3")
        # share y across conditions per row
    for r in range(4):
        axs = [fig.axes[r + 4 * c] for c in range(2)]
        lo = min(a.get_ylim()[0] for a in axs); hi_ = max(a.get_ylim()[1] for a in axs)
        for a in axs:
            a.set_ylim(lo, hi_)
    direction_key(fig.axes[0])

    # PCA on condition-averaged sqrt counts, shared axes for active and passive
    sq = d["sqrt_counts"]
    avg = {(p, k): sq[(P == p) & (dirs == k)].mean(0) for p in (False, True) for k in DIRS}
    X = np.concatenate(list(avg.values()))
    pca = PCA(3).fit(X - X.mean(0))
    ve = pca.explained_variance_ratio_ * 100
    i0 = np.argmin(np.abs(t - 0))
    pax = []
    for c, (p, title) in enumerate([(False, "Active reach"), (True, "Passive bump")]):
        ax = fig.add_subplot(gs[2 * c:2 * c + 2, 2])
        for k in DIRS:
            z = pca.transform(avg[(p, k)] - X.mean(0))
            z = gaussian_filter1d(z, 1.0, axis=0)
            ax.plot(z[:, 0], z[:, 1], color=dir_color(k), lw=2)
            ax.plot(*z[0, :2], "o", color=dir_color(k), ms=5, mfc="white")
            ax.plot(*z[i0, :2], "o", color=dir_color(k), ms=8, mec="k")
        ax.set_title(f"{title}: population trajectory")
        ax.set_xlabel(f"PC1 ({ve[0]:.0f}% var)"); ax.set_ylabel(f"PC2 ({ve[1]:.0f}% var)")
        pax.append(ax)
    lims = [min(a.get_xlim()[0] for a in pax), max(a.get_xlim()[1] for a in pax),
            min(a.get_ylim()[0] for a in pax), max(a.get_ylim()[1] for a in pax)]
    for a in pax:
        a.set_xlim(lims[:2]); a.set_ylim(lims[2:])
    pax[0].plot([], [], "o", color="0.5", mfc="white", label="−200 ms")
    pax[0].plot([], [], "o", color="0.5", mec="k", ms=8, label="onset")
    pax[0].legend(loc="lower right", frameon=False)
    fig.suptitle("Area 2 responses to active reaches and passive bumps "
                 f"({len(P)} trials, {sq.shape[2]} units; colour = direction)", fontsize=17, y=0.995)
    save(fig, "fig1_data")


from src.figs_results import fig3, fig4, fig5  # noqa: E402

FIGS = {"fig1": fig1, "fig3": fig3, "fig4": fig4, "fig5": fig5}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
