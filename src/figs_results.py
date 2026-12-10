"""Fig 3 (model comparison + synthetic null) and Fig 4 (switch analysis), from cached results."""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import data
from .plotting import TALK, T, fs, save, suptitle
from .switches import NEAR_MS, first_switch_times, peak_times

R = C.RESULTS_DIR
ORDER = ["M0", "M1", "M2", "M3", "M3_K3"]
LABELS = {"M0": "M0\nLDS", "M1": "M1\nLDS+onset", "M2": "M2\nLDS+onset\n+force",
          "M3": "M3\nSLDS K=2", "M3_K3": "M3\nSLDS K=3"}
TALK_LABELS = {"M0": "M0", "M1": "M1", "M2": "M2", "M3": "SLDS\nK=2", "M3_K3": "SLDS\nK=3"}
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
    if "fold" not in nd:
        nd["fold"] = 0
    # A null dataset is a (fold, dataset) pair: each fold has its own generator and split.
    sel = nd.loc[nd.groupby(["fold", "dataset", "model"]).train_elbo_per_bin.idxmax()]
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
    panels = [("fc_bits_per_spike_passive", T("Onset forecast, passive trials\n(bits/spike, all neurons)",
                                              "Forecast (passive trials)"), "bits_per_spike_passive"),
              ("bits_per_spike", T("Co-smoothing\n(bits/spike, held-out neurons)", "Co-smoothing"), None)]
    for ax, (key, title, pkey) in zip(axes[:2], panels):
        for i, m in enumerate(ORDER):
            a = df[df.model == m][key]
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(a)), a, s=22, color=COL[m], alpha=0.45, lw=0)
            s = sel[sel.model == m][key]
            ax.errorbar(i + 0.32, s.mean(), yerr=s.sem(), fmt="D", color=COL[m], mec="k", ms=9, capsize=5, lw=2)
        if pkey is not None and not psth.empty:
            ax.axhline(psth[pkey].mean(), color="0.35", ls=":", lw=2)
            if TALK:
                ax.text(-0.45, psth[pkey].mean(), "PSTH", va="bottom", fontsize=fs(11), color="0.3")
            else:
                ax.text(len(ORDER) - 0.5, psth[pkey].mean(), " PSTH\n reference", va="center", fontsize=fs(11), color="0.3")
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([(TALK_LABELS if TALK else LABELS)[m] for m in ORDER], fontsize=fs(11.5))
        ax.set_title(title); ax.set_ylabel("bits/spike")
        ax.axvspan(2.55, 4.6, color=COL["M3"], alpha=0.05, lw=0)
    if not TALK:
        axes[0].text(0.01, 0.02, "dots: fold × seed   ◆: best-ELBO seed, mean ± SEM over 5 folds",
                     transform=axes[0].transAxes, fontsize=fs(10.5), color="0.3")

    # Panel C: M3 - M2 gain, real vs synthetic null
    ax = axes[2]
    metrics = [("fc_bits_per_spike_passive", "Forecast\n(passive)"), ("bits_per_spike", T("Co-smoothing", "Co-\nsmoothing"))]
    for i, (key, lab) in enumerate(metrics):
        real = _paired_gain(sel, key, "fold")
        ax.scatter(np.full(len(real), i - 0.12), real, color=REAL, s=55, zorder=3,
                   label=T("real data (5 folds)", "real (5 folds)") if i == 0 else None)
        ax.plot([i - 0.25, i + 0.01], [real.mean()] * 2, color=REAL, lw=3)
        if nsel is not None:
            null = _paired_gain(nsel, key, ["fold", "dataset"])
            if len(null):
                lo, hi = np.percentile(null, [2.5, 97.5]) if len(null) >= 10 else (null.min(), null.max())
                ax.add_patch(plt.Rectangle((i + 0.03, lo), 0.3, hi - lo, color=NULL, alpha=0.25, lw=0,
                                           label=T(f"synthetic null (data from M2, n={len(null)})", f"null (n={len(null)})") if i == 0 else None))
                ax.scatter(np.full(len(null), i + 0.18), null, color=NULL, s=22, zorder=3)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m[1] for m in metrics])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(T("M3 (SLDS) − M2 (LDS+force), bits/spike", "SLDS − M2 (bits/spike)"))
    ax.set_title(T("Does switching help?\n(> 0 favours SLDS)", "Does switching help?"))
    ax.legend(loc="lower right", frameon=False, fontsize=fs(10.5))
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
        for _, r in nsel[nsel.model == "M3"].sort_values(["fold", "dataset"]).iterrows():
            z = np.load(R / "null" / f"sim{r.dataset}_M3_D{r.D}_fold{r.fold}_seed{r.seed}.npz")
            null_ft.append(first_switch_times(z["z_full"], t)); null_tid.append(z["test_idx"])
            if null_z0 is None:
                null_z0 = (z["z_full"], z["test_idx"], f"{int(r.dataset)} (fold {int(r.fold)})")
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 4, hspace=T(0.45, 0.6), wspace=T(0.35, 0.5))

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
    im = heat(ax, real_z0[0], real_z0[1], T("Real data: SLDS regime posterior (fold 0)", "Real data"))
    ax2 = fig.add_subplot(gs[0, 2:4])
    if null_z0 is not None:
        heat(ax2, null_z0[0], null_z0[1], T(f"Data simulated from M2 (no switches), sim {null_z0[2]}",
                                             "Simulated from M2 (no switches)"))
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
                   color="k", s=14 if len(per) <= 20 else 7, alpha=1 if len(per) <= 20 else 0.6, zorder=3)
    ax.axhline(chance, color="k", ls="--", lw=1.5)
    ax.text(0.5, chance + 0.01, "chance", va="bottom", ha="center", fontsize=fs(11))
    ax.set_xticks(range(len(vals))); ax.set_xticklabels([v[0] for v in vals])
    ax.set_ylim(0, 1); ax.set_ylabel(T(f"First switch within ±{NEAR_MS} ms\nof onset (passive, given switch)",
                                        f"Fraction within ±{NEAR_MS} ms"))
    ax.set_title(T("Switch locked to onset?", "Near onset?"))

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
        ax.set_xlabel(T(f"First switch − {lab} (ms)", "Switch time (ms)")); ax.set_ylabel("Density" if k == 0 else "")
        ax.set_title(T(f"Relative to {lab}", f"vs {lab}"))
        if TALK:
            ax.set_xticks([-300, 0, 300])
        if k == 0:
            ax.legend(frameon=False, fontsize=fs(T(11, 9.5)), loc=T("upper left", "upper right"))
    suptitle(fig, "Where does the SLDS put its switches? Real passive trials vs data simulated from the input-driven LDS",
                 fontsize=fs(16), y=0.995)
    save(fig, "fig4_switches")


def fig5():
    """What differs between the SLDS regimes: real data vs synthetic null."""
    js = json.loads((R / "regimes.json").read_text())
    z = np.load(R / "regimes.npz")
    t = data.load()["t_bins"]
    real, null = js["real"], js["null"]
    A_COL, B_COL = "#1f5fa8", "#d1495b"

    fig = plt.figure(figsize=(19, 5.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 0.8, 1.1, 1.3], wspace=T(0.38, 0.6))

    # (a) eigenvalues, real data
    ax = fig.add_subplot(gs[0])
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(th), np.sin(th), color="0.6", lw=1)
    for i in range(len(real)):
        for key, c, mk, lab in [("eig_A", A_COL, "o", T("regime A (pre-onset)", "regime A")),
                                ("eig_B", B_COL, "s", T("regime B (onset)", "regime B"))]:
            e = z[f"real{i}_{key}"]
            ax.scatter(e.real, e.imag, color=c, marker=mk, s=40, alpha=0.75, label=lab if i == 0 else None)
        e = z[f"m2_{i}_eig"]
        ax.scatter(e.real, e.imag, color="k", marker="x", s=30, alpha=0.6, label=T("M2 (single LDS)", "M2") if i == 0 else None)
    ax.set_xlim(0.55, 1.08); ax.set_ylim(-0.32, 0.32); ax.set_aspect("equal")
    ax.set_xlabel("Re(λ)"); ax.set_ylabel("Im(λ)")
    ax.set_title(T("Eigenvalues of A (real data, 5 folds)", "Eigenvalues"))
    if TALK:
        ax.legend(frameon=False, fontsize=fs(10), loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
                  handletextpad=0.1, columnspacing=0.6)
    else:
        ax.legend(frameon=False, fontsize=fs(10), loc="lower left")

    # (b) relative change in A between regimes
    ax = fig.add_subplot(gs[1])
    rng = np.random.default_rng(0)
    for x, grp, c, lab in [(0, real, REAL, "Real"), (1, null, NULL, "Null")]:
        v = [r["rel_A_change"] for r in grp]
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, color=c, s=50, zorder=3)
        ax.plot([x - 0.22, x + 0.22], [np.mean(v)] * 2, color=c, lw=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels([T("Real\n(5 folds)", "Real"), T(f"Null\n({len(null)} datasets)", "Null")])
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(0, 1)
    ax.set_ylabel("‖A_B − A_A‖ / ‖A_A‖")
    ax.set_title(T("How much do the\ndynamics differ?", "Change in A"))

    # (c) decomposition of f_B - f_A in neural space
    ax = fig.add_subplot(gs[2])
    terms = [("dynamics", "(A_B−A_A)x"), ("input_gain", "(V_B−V_A)u"), ("offset", "b_B−b_A")]
    w = 0.36
    for j, (grp, c, lab) in enumerate([(real, REAL, "Real"), (null, NULL, "Null")]):
        m = [np.mean([r["rms"][k] for r in grp]) for k, _ in terms]
        se = [np.std([r["rms"][k] for r in grp]) / np.sqrt(len(grp)) for k, _ in terms]
        ax.bar(np.arange(3) + (j - 0.5) * w, m, w, yerr=se, color=c, capsize=4, label=lab)
    ax.set_xticks(range(3))
    ax.set_xticklabels([T(f"{k.replace('_', ' ')}\n{f}", k.replace("_", "\n")) for k, f in terms], fontsize=fs(11))
    ax.set_ylabel(T("RMS effect on neurons\n(√count units, regime-B bins)", "RMS effect on neurons"))
    ax.set_title(T("What does the switch change?", "What changes"))
    ax.legend(frameon=False)

    # (d) occupancy of regime B over time
    ax = fig.add_subplot(gs[3])
    for grp, pref, ls in [(real, "real", "-"), (null, "null", "--")]:
        for cond, c in [("passive", REAL), ("active", A_COL)]:
            occ = np.stack([z[f"{pref}{i}_occ_{cond}"] for i in range(len(grp))])
            ax.plot(t, occ.mean(0), ls=ls, color=c if pref == "real" else "0.5" if cond == "passive" else "0.75",
                    lw=2.5, label=f"{'Real' if pref == 'real' else 'Null'} {cond}")
    ax.axvline(0, color="k", lw=1)
    ax.set_ylim(0, 1); ax.set_xlabel("Time from onset (ms)"); ax.set_ylabel("P(regime B)")
    ax.set_title(T("When is regime B occupied?", "Regime B occupancy"))
    if TALK:
        ax.legend(frameon=False, fontsize=fs(10), loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                  columnspacing=0.8)
    else:
        ax.legend(frameon=False, fontsize=fs(10.5), loc="upper left", ncol=2)
    suptitle(fig, "The SLDS regimes differ in dynamics (A) and input gain, not just an offset — far more than in the null",
                 fontsize=fs(16), y=1.03)
    save(fig, "fig5_regimes")
