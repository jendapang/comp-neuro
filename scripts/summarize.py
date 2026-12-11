"""Collect CV + forecast results into tables (results/summary_*.csv) and print them.

Per fold, the seed with the best training ELBO is "selected"; all seeds are kept for spread.
Usage:  .env/bin/python -m scripts.summarize
        .env/bin/python -m scripts.summarize --cv robustness_D8/cv --forecast robustness_D8/forecast --tag D8
        (the second writes results/summary_D8_*.csv)
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import config as C


def load_dir(sub):
    rows = [json.loads(p.read_text()) for p in sorted((C.RESULTS_DIR / sub).glob("*.json"))
            if not p.name.startswith("dsel")]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="cv", help="folder of CV fits under results/")
    ap.add_argument("--forecast", default="forecast", help="folder of forecast results under results/")
    ap.add_argument("--tag", default="", help="written as results/summary_<tag>_*.csv")
    a = ap.parse_args()
    pre = f"summary_{a.tag}_" if a.tag else "summary_"
    cv = load_dir(a.cv)
    fc = load_dir(a.forecast)
    if cv.empty:
        print("no results yet"); return
    cv["n_params_total"] = cv.n_params.apply(lambda x: x["total"])
    keys = ["model", "D", "fold", "seed"]
    fcm = fc[fc.model != "PSTH"].rename(columns=lambda c: c if c in keys else f"fc_{c}")
    df = cv.merge(fcm[[c for c in fcm.columns if c in keys or c.startswith("fc_")]], on=keys, how="left")
    df.to_csv(C.RESULTS_DIR / f"{pre}all_seeds.csv", index=False)

    sel = df.loc[df.groupby(["model", "fold"]).train_elbo_per_bin.idxmax()]
    sel.to_csv(C.RESULTS_DIR / f"{pre}selected.csv", index=False)
    cols = ["bits_per_spike", "r2_sqrt", "r2_rate_psth", "test_elbo_per_bin",
            "fc_bits_per_spike", "fc_bits_per_spike_passive", "fc_bits_per_spike_active"]
    cols = [c for c in cols if c in sel]
    g = sel.groupby("model")
    tab = pd.concat({"mean": g[cols].mean(), "sem": g[cols].sem()}, axis=1)
    tab.insert(0, "n_params", g.n_params_total.mean().round())
    tab.insert(0, "D(per fold)", g.D.apply(lambda x: ",".join(map(str, x))))
    tab.insert(0, "folds", g.size())
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("Selected seed per fold (best train ELBO); mean and SEM across folds:")
    print(tab.round(4).to_string())

    # paired differences vs M2 (same fold)
    piv = sel.pivot(index="fold", columns="model", values=[c for c in ["bits_per_spike", "fc_bits_per_spike",
                                                                        "fc_bits_per_spike_passive"] if c in sel])
    if "M2" in sel.model.values:
        print("\nPaired difference vs M2 (mean ± SEM across folds):")
        for metric in piv.columns.levels[0]:
            for m in piv[metric].columns:
                if m == "M2":
                    continue
                dlt = piv[metric][m] - piv[metric]["M2"]
                print(f"  {metric:28s} {m:6s} - M2: {dlt.mean():+.4f} ± {dlt.sem():.4f}  (folds>0: {(dlt > 0).sum()}/{dlt.notna().sum()})")

    print("\nSeed spread (std of bits/spike across seeds within fold, averaged over folds):")
    sp = df.groupby(["model", "fold"])[[c for c in ["bits_per_spike", "fc_bits_per_spike"] if c in df]].std().groupby("model").mean()
    print(sp.round(4).to_string())

    ps = fc[fc.model == "PSTH"]
    if not ps.empty:
        print(f"\nPSTH reference (forecast window): {ps.bits_per_spike.mean():.4f} ± {ps.bits_per_spike.sem():.4f} "
              f"(passive {ps.bits_per_spike_passive.mean():.4f})")
    dsel = sorted((C.RESULTS_DIR / "cv").glob("dsel_fold*.json"))
    for p in dsel:
        j = json.loads(p.read_text())
        print(f"{p.stem}: best D={j['best_D']}  inner-val bits/spike by D: "
              + ", ".join(f"{k}:{v:.4f}" for k, v in j["by_D"].items()))


if __name__ == "__main__":
    main()
