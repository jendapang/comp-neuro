"""Step 1: build the trial-aligned, binned dataset and print a verification summary.

Usage:  .env/bin/python -m scripts.prepare_data
"""
import numpy as np
import pandas as pd

from src import data


def summarize(d, log):
    P = d["passive"]
    print("\n================ DATA SUMMARY ================")
    print(f"Window {log['window_ms']} ms, {d['bin_ms']} ms bins -> {d['counts'].shape[1]} bins/trial")
    print(f"Trials kept: {log['n_trials_kept']}  (passive/bump: {P.sum()}, active/reach: {(~P).sum()})")
    print(f"  by NLB split: {pd.Series(d['nlb_split']).value_counts().to_dict()}")
    print(f"Units kept: {log['n_units_kept']}  (held-in {log['n_heldin_kept']}, held-out {log['n_heldout_kept']})")
    for u in log["units_dropped"]:
        print(f"  dropped unit {u['unit']}: {u['rate_hz']} Hz (held-out={u['heldout']})")
    tab = pd.crosstab(pd.Series(d["direction"], name="direction (deg)"),
                      pd.Series(np.where(P, "passive (bump_dir)", "active (target_dir)"), name=""))
    print("\nTrials per direction x condition:\n", tab.to_string())
    r = d["unit_rate_hz"]
    print(f"\nFiring rates (Hz): median {np.median(r):.1f}, range {r.min():.1f}-{r.max():.1f}")
    print(f"Mean spike count per bin: {d['counts'].mean():.3f}; max {d['counts'].max()}")

    print("\nEvent timing relative to alignment (ms):")
    for name, key, mask in [("passive go cue", "go_cue_rel_ms", P),
                            ("passive target on", "target_on_rel_ms", P),
                            ("passive trial start", "start_rel_ms", P),
                            ("active go cue", "go_cue_rel_ms", ~P),
                            ("active trial end", "end_rel_ms", ~P)]:
        x = d[key][mask]
        print(f"  {name:20s} min {np.nanmin(x):6.0f}  median {np.nanmedian(x):6.0f}  max {np.nanmax(x):6.0f}")
    w1 = log["window_ms"][1]
    gc = d["go_cue_rel_ms"][P]
    print(f"  passive trials with go cue inside window (< {w1} ms): {(gc < w1).sum()}/{P.sum()}"
          f"  (< 400 ms: {(gc < 400).sum()}, < 500 ms: {(gc < 500).sum()})")
    tg = d["target_on_rel_ms"][P]
    print(f"  passive trials with target shown before the bump: {(tg < 0).sum()}")
    en = d["end_rel_ms"][~P]
    print(f"  active trials ending before window end: {(en < w1).sum()}/{(~P).sum()}")

    fm = np.linalg.norm(d["force"], axis=-1)
    sp = np.linalg.norm(d["hand_vel"], axis=-1)
    t = d["t_bins"]
    for nm, m in [("passive", P), ("active", ~P)]:
        print(f"  {nm}: peak mean |force| {fm[m].mean(0).max():.2f} N at {t[fm[m].mean(0).argmax()]:.0f} ms; "
              f"peak mean speed {sp[m].mean(0).max():.1f} cm/s at {t[sp[m].mean(0).argmax()]:.0f} ms")


if __name__ == "__main__":
    out, log = data.build()
    path = data.save(out, log)
    print(f"Saved {path}")
    summarize(data.load(path), log)
