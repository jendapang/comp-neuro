"""Empirical p-values: real-data statistics against the synthetic-null distribution.

A null dataset is a (fold, dataset) pair (data simulated from that fold's best M2, fitted on that
fold's split). For each statistic we report

  * pooled: the real value (mean over the 5 folds, or pooled over test trials) against every null
    dataset, p = (1 + #null at least as extreme) / (N_null + 1);
  * per fold: real fold f against the null datasets generated for fold f only (same generator and
    split), so the comparison is exactly matched.

Statistics (direction of "extreme" in brackets)
  near_onset    first switch within +/-60 ms of onset, passive test trials with a switch   [>= real]
  fc_gap        M3 - M2 onset forecast, passive trials, bits/spike                          [<= real]
  cs_gap        M3 - M2 co-smoothing, bits/spike                                            [<= real]
  rel_A_change  ||A_B - A_A|| / ||A_A|| between SLDS regimes (needs analyze_regimes)        [>= real]

Writes results/null_stats.json.  Usage:  .env/bin/python -m scripts.null_stats
"""
import json

import numpy as np

from src import config as C
from src import data
from src.figs_results import load_cv, load_null
from src.switches import switch_stats

R = C.RESULTS_DIR


def pval(real, null, greater):
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    k = np.sum(null >= real) if greater else np.sum(null <= real)
    return float((1 + k) / (len(null) + 1)), int(len(null))


def gaps(sel, key, by):
    p = sel.pivot_table(index=by, columns="model", values=key)
    return (p["M3"] - p["M2"]).dropna()


def main():
    d = data.load()
    t = d["t_bins"]
    _, sel = load_cv()
    _, nsel = load_null()
    if nsel is None:
        print("no null results yet"); return
    folds_null = sorted(nsel.fold.unique())
    out = {"n_null_datasets": int(nsel[nsel.model == "M3"].shape[0]),
           "null_folds": [int(f) for f in folds_null],
           "null_datasets_per_fold": {int(f): int(((nsel.model == "M3") & (nsel.fold == f)).sum())
                                      for f in folds_null},
           "stats": {}}

    # ---- switch timing (near onset, passive, given a switch)
    real_near, real_pool = {}, []
    for _, r in sel[sel.model == "M3"].iterrows():
        z = np.load(R / "cv" / f"M3_D{r.D}_fold{r.fold}_seed{r.seed}.npz")
        pas = d["passive"][z["test_idx"]]
        real_near[int(r.fold)] = switch_stats(z["z_full"][pas], t)["frac_near_onset_given_switch"]
        real_pool.append(z["z_full"][pas])
    real_near_pooled = switch_stats(np.concatenate(real_pool), t)["frac_near_onset_given_switch"]
    m3 = nsel[nsel.model == "M3"]
    null_near = m3.switch_passive.apply(lambda s: s["frac_near_onset_given_switch"]).values
    stats = {"near_onset": dict(real=real_near_pooled, null=null_near, folds=m3.fold.values,
                                real_by_fold=real_near, greater=True)}

    # ---- predictive gaps (M3 - M2)
    for name, key in (("fc_gap", "fc_bits_per_spike_passive"), ("cs_gap", "bits_per_spike")):
        rg = gaps(sel, key, "fold")
        ng = gaps(nsel, key, ["fold", "dataset"])
        stats[name] = dict(real=float(rg.mean()), null=ng.values,
                           folds=ng.index.get_level_values("fold").values,
                           real_by_fold={int(f): float(v) for f, v in rg.items()}, greater=False)

    # ---- regime difference
    rj = R / "regimes.json"
    if rj.exists():
        js = json.loads(rj.read_text())
        if js["null"]:
            stats["rel_A_change"] = dict(
                real=float(np.mean([r["rel_A_change"] for r in js["real"]])),
                null=np.array([r["rel_A_change"] for r in js["null"]]),
                folds=np.array([r.get("fold", 0) for r in js["null"]]),
                real_by_fold={int(r["fold"]): r["rel_A_change"] for r in js["real"]}, greater=True)
            out["rel_A_change_min_real_vs_max_null"] = [
                float(min(r["rel_A_change"] for r in js["real"])),
                float(max(r["rel_A_change"] for r in js["null"]))]

    for name, s in stats.items():
        null = np.asarray(s["null"], float)
        p, n = pval(s["real"], null, s["greater"])
        by_fold = {}
        for f, rv in sorted(s["real_by_fold"].items()):
            nf = null[s["folds"] == f]
            if len(nf):
                pf, nn = pval(rv, nf, s["greater"])
                by_fold[f] = dict(real=float(rv), null_mean=float(np.nanmean(nf)), p=pf, n_null=nn)
        out["stats"][name] = dict(
            real=float(s["real"]), null_mean=float(np.nanmean(null)), null_sd=float(np.nanstd(null)),
            null_range=[float(np.nanmin(null)), float(np.nanmax(null))],
            null_95=[float(v) for v in np.nanpercentile(null, [2.5, 97.5])],
            direction=">=" if s["greater"] else "<=", p=p, n_null=n, by_fold=by_fold)

    print(f"Synthetic null: {out['n_null_datasets']} datasets over folds {out['null_folds']} "
          f"(per fold: {out['null_datasets_per_fold']}); smallest possible p = "
          f"{1 / (out['n_null_datasets'] + 1):.3f}")
    for name, s in out["stats"].items():
        print(f"\n{name}: real {s['real']:.4f} | null {s['null_mean']:.4f} ± {s['null_sd']:.4f} "
              f"(range {s['null_range'][0]:.4f} to {s['null_range'][1]:.4f}) | "
              f"p (null {s['direction']} real) = {s['p']:.4f}  [n={s['n_null']}]")
        for f, b in s["by_fold"].items():
            print(f"    fold {f}: real {b['real']:.4f} vs null mean {b['null_mean']:.4f}  "
                  f"p = {b['p']:.3f} [n={b['n_null']}]")
    (R / "null_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
