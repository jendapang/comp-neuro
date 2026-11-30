"""Fig 3 (model comparison + synthetic null) and Fig 4 (switch analysis), from cached results."""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import data
from .plotting import save
from .switches import NEAR_MS, first_switch_times, peak_times

R = C.RESULTS_DIR
ORDER = ["M0", "M1", "M2", "M3", "M3_K3"]
LABELS = {"M0": "M0\nLDS", "M1": "M1\nLDS+onset", "M2": "M2\nLDS+onset\n+force",
          "M3": "M3\nSLDS K=2", "M3_K3": "M3\nSLDS K=3"}
COL = {"M0": "#9e9e9e", "M1": "#7fa7d1", "M2": "#1f5fa8", "M3": "#d1495b", "M3_K3": "#e8919c"}
REAL, NULL = "#d1495b", "#6c6c6c"


def load_cv():
    cv = pd.DataFrame([json.loads(open(p).read()) for p in glob.glob(str(R / "cv" / "M*.json"))])
    fc = pd.DataFrame([json.loads(open(p).read()) for p in glob.glob(str(R / "forecast" / "M*.json"))])
    keys = ["model", "D", "fold", "seed"]
    fc = fc[keys + [c for c in fc.columns if c.startswith("bits_per_spike") or c.startswith("r2")]]
    fc = fc.rename(columns=lambda c: c if c in keys else f"fc_{c}")
    df = cv.merge(fc, on=keys)
    sel = df.loc[df.groupby(["model", "fold"]).train_elbo_per_bin.idxmax()]
    return df, sel


def load_null():
    files = glob.glob(str(R / "null" / "sim*.json"))
    if not files:
        return None, None
    nd = pd.DataFrame([json.loads(open(p).read()) for p in files])
    sel = nd.loc[nd.groupby(["dataset", "model"]).train_elbo_per_bin.idxmax()]
    return nd, sel


def _paired_gain(sel, key, by):
    p = sel.pivot(index=by, columns="model", values=key)
    return (p["M3"] - p["M2"]).dropna() if {"M2", "M3"} <= set(p.columns) else pd.Series(dtype=float)


def fig3():
    df, sel = load_cv()
    nd, nsel = load_null()
    psth = pd.DataFrame([json.loads(open(p).read()) for p in glob.glob(str(R / "forecast" / "PSTH_*.json"))])
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
    panels = [("fc_bits_per_spike_passive", "Onset forecast, passive trials\n(bits/spike, all neurons)",
               "bits_per_spike_passive"),
              ("bits_per_spike", "Co-smoothing\n(bits/spike, held-out neurons)", None)]
    for ax, (key, title, pkey) in zip(axes[:2], panels):
        for i, m in enumerate(ORDER):
            a = df[df.model == m][key]
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(a)), a, s=22, color=COL[m], alpha=0.45, lw=0)
            s = sel[sel.model == m][key]
            ax.errorbar(i + 0.32, s.mean(), yerr=s.sem(), fmt="D", color=COL[m], mec="k", ms=9, capsize=5, lw=2)
        if pkey is not None and not psth.empty:
            ax.axhline(psth[pkey].mean(), color="0.35", ls=":", lw=2)
            ax.text(len(ORDER) - 0.5, psth[pkey].mean(), " PSTH\n reference", va="center", fontsize=11, color="0.3")
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LABELS[m] for m in ORDER], fontsize=11.5)
        ax.set_title(title); ax.set_ylabel("bits/spike")
        ax.axvspan(2.55, 4.6, color=COL["M3"], alpha=0.05, lw=0)
    axes[0].text(0.01, 0.02, "dots: fold × seed   ◆: best-ELBO seed, mean ± SEM over 5 folds",
                 transform=axes[0].transAxes, fontsize=10.5, color="0.3")

    # Panel C: M3 - M2 gain, real vs synthetic null
    ax = axes[2]
    metrics = [("fc_bits_per_spike_passive", "Forecast\n(passive)"), ("bits_per_spike", "Co-smoothing")]
    for i, (key, lab) in enumerate(metrics):
        real = _paired_gain(sel, key, "fold")
        ax.scatter(np.full(len(real), i - 0.12), real, color=REAL, s=55, zorder=3,
                   label="real data (5 folds)" if i == 0 else None)
        ax.plot([i - 0.25, i + 0.01], [real.mean()] * 2, color=REAL, lw=3)
        if nsel is not None:
            null = _paired_gain(nsel, key, "dataset")
            if len(null):
                lo, hi = np.percentile(null, [2.5, 97.5]) if len(null) >= 10 else (null.min(), null.max())
                ax.add_patch(plt.Rectangle((i + 0.03, lo), 0.3, hi - lo, color=NULL, alpha=0.25, lw=0,
                                           label=f"synthetic null (data from M2, n={len(null)})" if i == 0 else None))
                ax.scatter(np.full(len(null), i + 0.18), null, color=NULL, s=22, zorder=3)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m[1] for m in metrics])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("M3 (SLDS) − M2 (LDS+force), bits/spike")
    ax.set_title("Does switching help?\n(> 0 favours SLDS)")
    ax.legend(loc="lower right", frameon=False, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig3_model_comparison")


def _oriented(z):
    """Relabel K=2 regimes so regime 0 dominates before onset; return P(regime 1)."""
    p1 = z[..., 1]
    if p1[:, :5].mean() > 0.5:
        p1 = 1 - p1
    return p1


def fig4():
    d = data.load()
    t = d["t_bins"]
    df, sel = load_cv()
    nd, nsel = load_null()

    # real: all folds, best-ELBO seed for M3
    real_ft, real_tid, real_z0 = [], [], None
    for _, r in sel[sel.model == "M3"].sort_values("fold").iterrows():
        z = np.load(R / "cv" / f"M3_D{r.D}_fold{r.fold}_seed{r.seed}.npz")
        real_ft.append(first_switch_times(z["z_full"], t)); real_tid.append(z["test_idx"])
        if r.fold == 0:
            real_z0 = (z["z_full"], z["test_idx"])
    real_ft = np.concatenate(real_ft); real_tid = np.concatenate(real_tid)
    null_ft, null_tid, null_z0 = [], [], None
    if nsel is not None:
        for _, r in nsel[nsel.model == "M3"].sort_values("dataset").iterrows():
            z = np.load(R / "null" / f"sim{r.dataset}_M3_D{r.D}_fold{r.fold}_seed{r.seed}.npz")
            null_ft.append(first_switch_times(z["z_full"], t)); null_tid.append(z["test_idx"])
            if null_z0 is None:
                null_z0 = (z["z_full"], z["test_idx"], int(r.dataset))
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.35)

    def heat(ax, zz, tid, title):
        pas = d["passive"][tid]
        p1 = _oriented(zz[pas])
        order = np.lexsort((np.nan_to_num(first_switch_times(zz[pas], t), nan=1e9), d["direction"][tid][pas]))
        im = ax.imshow(p1[order], aspect="auto", cmap="Greys", vmin=0, vmax=1,
                       extent=[t[0] - 10, t[-1] + 10, len(order), 0])
        ax.axvline(0, color=REAL, lw=2)
        ax.set_title(title); ax.set_xlabel("Time from bump onset (ms)"); ax.set_ylabel("Passive test trials")
        return im

    ax = fig.add_subplot(gs[0, 0:2])
    im = heat(ax, real_z0[0], real_z0[1], "Real data: SLDS regime posterior (fold 0)")
    ax2 = fig.add_subplot(gs[0, 2:4])
    if null_z0 is not None:
        heat(ax2, null_z0[0], null_z0[1], f"Data simulated from M2 (no switches), sim {null_z0[2]}")
    else:
        ax2.text(0.5, 0.5, "null not run yet", ha="center", transform=ax2.transAxes); ax2.axis("off")
    cb = fig.colorbar(im, ax=[ax, ax2], fraction=0.015, pad=0.01); cb.set_label("P(regime B)")

    # bottom row: near-onset fraction + switch-time histograms
    def frac_near(ft, tid):
        pas = d["passive"][tid]; f = ft[pas]; f = f[~np.isnan(f)]
        return np.mean(np.abs(f) <= NEAR_MS)
    ax = fig.add_subplot(gs[1, 0])
    vals = [("Real", frac_near(real_ft, real_tid), REAL)]
    if null_ft:
        per = [frac_near(f, i) for f, i in zip(null_ft, null_tid)]
        vals.append(("Null", np.mean(per), NULL))
    chance = np.mean(np.abs(t[1:]) <= NEAR_MS)
    for i, (lab, v, c) in enumerate(vals):
        ax.bar(i, v, color=c, width=0.6)
    if null_ft:
        ax.scatter(np.full(len(per), 1) + np.random.default_rng(1).uniform(-0.15, 0.15, len(per)), per,
                   color="k", s=14, zorder=3)
    ax.axhline(chance, color="k", ls="--", lw=1.5)
    ax.text(0.98, chance + 0.01, "chance", va="bottom", ha="right", fontsize=11, transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(vals))); ax.set_xticklabels([v[0] for v in vals])
    ax.set_ylim(0, 1); ax.set_ylabel(f"First switch within ±{NEAR_MS} ms\nof onset (passive, given switch)")
    ax.set_title("Switch locked to onset?")

    pf, pv = peak_times(d, np.arange(len(d["passive"])))
    bins = np.arange(-400, 420, 20)
    for k, (ref, lab) in enumerate([(np.zeros(len(pf)), "bump onset"), (pf, "peak |force|"), (pv, "peak hand speed")]):
        ax = fig.add_subplot(gs[1, k + 1])
        for ft, tid, c, name in [(real_ft, real_tid, REAL, "real")] + \
                ([(np.concatenate(null_ft), np.concatenate(null_tid), NULL, "null")] if null_ft else []):
            pas = d["passive"][tid]
            x = (ft - ref[tid])[pas]; x = x[~np.isnan(x)]
            ax.hist(x, bins=bins, density=True, histtype="stepfilled" if name == "null" else "step",
                    color=c, alpha=0.4 if name == "null" else 1, lw=2.5, label=f"{name} (n={len(x)})")
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel(f"First switch − {lab} (ms)"); ax.set_ylabel("Density" if k == 0 else "")
        ax.set_title(f"Relative to {lab}")
        if k == 0:
            ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.suptitle("Where does the SLDS put its switches? Real passive trials vs data simulated from the input-driven LDS",
                 fontsize=16, y=0.995)
    save(fig, "fig4_switches")
