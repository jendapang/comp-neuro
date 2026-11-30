"""Switch detection and timing from SLDS discrete-state posteriors.

Definition (fixed before looking at results):
  - MAP regime per bin from the posterior over discrete states (all neurons, whole trial).
  - A "switch" is any bin where the MAP regime differs from the previous bin.
  - The trial's switch time is the time (bin centre, ms) of the FIRST switch after the window start.
  - "Switch near onset" = first switch within +/- 60 ms of the alignment event.
Chance level for "near onset" is computed by placing the first switch uniformly among the
bins where a switch can occur (bins 1..T-1).
"""
import numpy as np

NEAR_MS = 60


def first_switch_times(z_post, t_bins):
    """z_post: (n, T, K) posterior probabilities. Returns (n,) first-switch time in ms (nan if none)."""
    zmap = z_post.argmax(-1)
    ch = np.diff(zmap, axis=1) != 0
    tt = t_bins[1:]
    return np.array([tt[c][0] if c.any() else np.nan for c in ch])


def switch_stats(z_post, t_bins, near_ms=NEAR_MS):
    ft = first_switch_times(z_post, t_bins)
    has = ~np.isnan(ft)
    near = np.abs(ft) <= near_ms
    tt = t_bins[1:]
    chance = np.mean(np.abs(tt) <= near_ms)
    return dict(frac_any_switch=float(has.mean()),
                frac_near_onset=float(near.mean()),                # over all trials
                frac_near_onset_given_switch=float(near[has].mean()) if has.any() else np.nan,
                chance_near_onset_given_switch=float(chance),
                n_trials=int(len(ft)))


def peak_times(d, idx, window_ms=(0, 300)):
    """Per-trial time (ms) of peak |force| and peak hand speed within window_ms, from 1 ms data."""
    t = d["t_1ms"]
    m = (t >= window_ms[0]) & (t < window_ms[1])
    f = np.linalg.norm(d["force_1ms"][idx][:, m], axis=-1)
    v = np.linalg.norm(d["hand_vel_1ms"][idx][:, m], axis=-1)
    return t[m][f.argmax(1)], t[m][v.argmax(1)]
