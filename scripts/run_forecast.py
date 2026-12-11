"""Compute the onset-forecast metric for every saved CV model (results/cv/models/*.pkl).

Writes results/forecast/<tag>.json (skips existing) plus a PSTH reference per fold.
Usage:  .env/bin/python -m scripts.run_forecast [--pattern 'M2_*'] [--cv cv --out forecast]
"""
import src  # noqa: F401  (single-threaded BLAS)
import argparse
import json
import pickle

import numpy as np

from src import config as C
from src import data
from src.evaluate import outer_folds, strata
from src.forecast import forecast, psth_baseline, score
from src.models import MODELS, build_inputs, force_scale_from
from src.evaluate import bits_per_spike, r2

OUT = C.RESULTS_DIR / "forecast"


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--cv", default="cv", help="folder of CV fits under results/ (default: cv)")
    ap.add_argument("--out", default="forecast", help="output folder under results/ (default: forecast)")
    a = ap.parse_args()
    OUT = C.RESULTS_DIR / a.out
    cv_dir = C.RESULTS_DIR / a.cv
    OUT.mkdir(parents=True, exist_ok=True)
    d = data.load()
    folds = outer_folds(d)
    onset = int(np.argmin(np.abs(d["t_bins"] - d["bin_ms"] / 2)))
    grp = np.where(d["passive"], "passive", "active")

    # PSTH reference per fold
    for f, (tr, te) in enumerate(folds):
        p = OUT / f"PSTH_fold{f}.json"
        if p.exists():
            continue
        lam = psth_baseline(d["counts"][tr], strata(d)[tr], d["counts"][te], strata(d)[te])[:, onset:]
        y = d["counts"][te][:, onset:].astype(float)
        lam_null = d["counts"][tr].mean((0, 1))
        res = dict(model="PSTH", fold=f, **score(lam, np.sqrt(lam), y, d["sqrt_counts"][te][:, onset:],
                                                 lam_null, grp[te]))
        p.write_text(json.dumps(res, indent=1))
        print(f"PSTH fold{f}: {res['bits_per_spike']:.4f} (passive {res['bits_per_spike_passive']:.4f})")

    for mp in sorted((cv_dir / "models").glob(f"{a.pattern}.pkl")):
        tag = mp.stem
        p = OUT / f"{tag}.json"
        if p.exists():
            continue
        meta = json.loads((cv_dir / f"{tag}.json").read_text())
        f = meta["fold"]; tr, te = folds[f]
        model = pickle.load(open(mp, "rb"))
        U = build_inputs(d, MODELS[meta["model"]]["inputs"], force_scale_from(d, tr))
        X = [d["sqrt_counts"][i].astype(float) for i in te]
        rates, mus, z_pre = forecast(model, X, [U[i] for i in te], onset, a.n_samples, seed=meta["seed"])
        lam_null = d["counts"][tr].mean((0, 1))
        res = dict(model=meta["model"], D=meta["D"], K=meta["K"], seed=meta["seed"], fold=f,
                   train_elbo_per_bin=meta["train_elbo_per_bin"],
                   **score(rates, mus, d["counts"][te][:, onset:].astype(float),
                           d["sqrt_counts"][te][:, onset:], lam_null, grp[te]))
        p.write_text(json.dumps(res, indent=1))
        np.savez_compressed(OUT / f"{tag}.npz", rates=rates.astype(np.float32), z_pre=z_pre)
        print(f"{tag}: forecast bits/spike {res['bits_per_spike']:.4f} "
              f"(passive {res['bits_per_spike_passive']:.4f}, active {res['bits_per_spike_active']:.4f}) "
              f"R2 {res['r2_sqrt']:.3f}", flush=True)


if __name__ == "__main__":
    main()
