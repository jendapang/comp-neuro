"""Synthetic null: does an SLDS 'find switches' (and beat the LDS) in data with no switches?

1. Take the fitted M2 (input-driven LDS + force) for one CV fold (seed with best training ELBO).
2. Simulate a full dataset from it: same 356 trials, same inputs (real onset times, directions and
   force traces). Latents follow M2's fixed dynamics; spike counts are Poisson with the rate the
   Gaussian-on-sqrt model implies, lambda = (C x + d)^2 + sigma^2, so simulated data are counts like
   the real data.
3. Run the identical pipeline on the simulated data: same fold split, fit M2 and M3 (K=2) with the
   same seeds and iterations, co-smoothing + forecast metrics + switch statistics on test trials.

The null can be run on several CV folds: each fold uses its own fitted M2 as the generator and its
own train/test split, so null datasets are (fold, dataset) pairs. Simulation seeds are
10_000 + 1000 * fold + dataset (fold 0 reproduces the original 10-dataset null exactly).

Each (fold, dataset, model, seed) result is saved to results/null/ as soon as it finishes (resumable).
Usage:  .env/bin/python -m scripts.run_null --datasets 0 1 2 --folds 0 1 2 3 4 --seeds 0 1 2 --num-iters 150
"""
import src  # noqa: F401  (single-threaded BLAS)
import argparse
import json
import pickle
import time

import numpy as np
import numpy.random as npr

from src import config as C
from src import data
from src.evaluate import outer_folds
from src.forecast import forecast, score
from src.models import MODELS, build_inputs, force_scale_from
from src.switches import first_switch_times, switch_stats
from scripts.run_cv import fit_and_eval

OUT = C.RESULTS_DIR / "null"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


def best_m2(fold):
    cands = []
    for p in (C.RESULTS_DIR / "cv").glob(f"M2_D*_fold{fold}_seed*.json"):
        r = json.loads(p.read_text())
        cands.append((r["train_elbo_per_bin"], p.stem))
    tag = max(cands)[1]
    return tag, pickle.load(open(C.RESULTS_DIR / "cv" / "models" / f"{tag}.pkl", "rb"))


def sim_seed(fold, dataset):
    return 10_000 + 1000 * fold + dataset


def simulate(model, U, seed):
    npr.seed(seed)
    rng = np.random.default_rng(seed)
    em = model.emissions
    Cm, dv, sig2 = em.Cs[0], em.ds[0], np.exp(em.inv_etas[0])
    counts, xs = [], []
    for u in U:
        x = model.sample(u.shape[0], input=u)[-2]   # LDS returns (x, y); SLDS (z, x, y)
        lam = (x @ Cm.T + dv) ** 2 + sig2
        counts.append(rng.poisson(lam))
        xs.append(x)
    return np.stack(counts), np.stack(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--folds", "--fold", nargs="+", type=int, default=[0], dest="folds")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["M2", "M3"])
    ap.add_argument("--num-iters", type=int, default=150)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    d_real = data.load()
    folds = outer_folds(d_real)
    onset = int(np.argmin(np.abs(d_real["t_bins"] - d_real["bin_ms"] / 2)))
    grp = np.where(d_real["passive"], "passive", "active")
    log(f"=== run_null {vars(a)}")
    for fold in a.folds:
        run_fold(a, d_real, folds, fold, onset, grp)


def run_fold(a, d_real, folds, fold, onset, grp):
    tr, te = folds[fold]
    src_tag, gen = best_m2(fold)
    U = build_inputs(d_real, MODELS["M2"]["inputs"], force_scale_from(d_real, tr))
    log(f"fold {fold}: generator = {src_tag}")
    for j in a.datasets:
        sim_path = OUT / f"sim{j}_fold{fold}.npz"
        if sim_path.exists():
            z = np.load(sim_path); counts = z["counts"]
        else:
            counts, xs = simulate(gen, U, sim_seed(fold, j))
            np.savez_compressed(sim_path, counts=counts.astype(np.int16), x=xs.astype(np.float32),
                                generator=src_tag)
        d = dict(d_real)
        d["counts"] = counts
        d["sqrt_counts"] = np.sqrt(counts).astype(np.float32)
        D = int(src_tag.split("_D")[1].split("_")[0])
        for m in a.models:
            for s in a.seeds:
                tag = f"sim{j}_{m}_D{D}_fold{fold}_seed{s}"
                if (OUT / f"{tag}.json").exists():
                    continue
                t0 = time.time()
                res, model, extra = fit_and_eval(d, tr, te, m, D, s, a.num_iters)
                X = [d["sqrt_counts"][i].astype(float) for i in te]
                rates, mus, _ = forecast(model, X, [U[i] for i in te], onset, seed=s)
                fc = score(rates, mus, d["counts"][te][:, onset:].astype(float),
                           d["sqrt_counts"][te][:, onset:], d["counts"][tr].mean((0, 1)), grp[te])
                res.update({f"fc_{k}": v for k, v in fc.items()})
                res.update(dataset=j, fold=fold, generator=src_tag)
                if "z_full" in extra:
                    pas = d["passive"][te]
                    res["switch_passive"] = switch_stats(extra["z_full"][pas], d["t_bins"])
                    res["switch_active"] = switch_stats(extra["z_full"][~pas], d["t_bins"])
                    extra["first_switch_ms"] = first_switch_times(extra["z_full"], d["t_bins"])
                res.pop("train_elbo_trace", None)
                (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
                np.savez_compressed(OUT / f"{tag}.npz", **extra)
                msg = (f"{tag}: cosmooth {res['bits_per_spike']:.4f} forecast {res['fc_bits_per_spike']:.4f} "
                       f"trainELBO {res['train_elbo_per_bin']:.4f}")
                if "switch_passive" in res:
                    msg += f" near-onset(passive) {res['switch_passive']['frac_near_onset']:.2f}"
                log(msg + f" [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
