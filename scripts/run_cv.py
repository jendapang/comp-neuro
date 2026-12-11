"""Cross-validated fitting of M0-M3 with co-smoothing evaluation.

Each (model, D, fold, seed) result is written to results/cv/ as soon as it finishes, and
existing results are skipped, so the script can be interrupted and resumed.

Examples
  .env/bin/python -m scripts.run_cv --models M0 M1 M2 --folds 0 --seeds 0 --D 4
  .env/bin/python -m scripts.run_cv --models M0 M1 M2 --folds 0 1 2 3 4 --seeds 0 1 2 --select-D
  .env/bin/python -m scripts.run_cv ... --select-D --out robustness_D8/cv   # separate results folder
"""
import src  # noqa: F401  (sets single-threaded BLAS before numpy loads)
import argparse
import json
import pickle
import time

import numpy as np

from src import config as C
from src import data
from src.evaluate import cosmooth, inner_split, outer_folds, psth_r2, strata
from src.models import (MODELS, build_inputs, fit_model, force_scale_from, n_params,
                        posterior)

OUT = C.RESULTS_DIR / "cv"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


def prep(d, idx, kind, fscale):
    U = build_inputs(d, kind, fscale)
    return ([d["sqrt_counts"][i].astype(float) for i in idx], [U[i] for i in idx])


def fit_and_eval(d, train_idx, test_idx, model_name, D, seed, num_iters, feedthrough=False):
    spec = MODELS[model_name]
    fscale = force_scale_from(d, train_idx)
    Xtr, Utr = prep(d, train_idx, spec["inputs"], fscale)
    Xte, Ute = prep(d, test_idx, spec["inputs"], fscale)
    ho = d["is_heldout"]
    lam_null = d["counts"][train_idx][..., ho].mean((0, 1))
    t0 = time.time()
    model, elbos, _ = fit_model(Xtr, Utr, D, spec["K"], seed, num_iters, feedthrough)
    t_fit = time.time() - t0
    n_bins = sum(x.shape[0] for x in Xtr)
    m, q_in, mu = cosmooth(model, Xte, d["counts"][test_idx], Ute, ho, lam_null)
    m["r2_rate_psth"] = psth_r2(d["counts"][test_idx][..., ho].astype(float),
                                mu ** 2 + np.exp(model.emissions.inv_etas[0][ho]),
                                strata(d)[test_idx])
    te_elbos, q_full = posterior(model, Xte, Ute)
    n_te = sum(x.shape[0] for x in Xte)
    res = dict(model=model_name, D=D, K=spec["K"], seed=seed, num_iters=num_iters,
               feedthrough=feedthrough, n_train=len(train_idx), n_test=len(test_idx),
               train_elbo_per_bin=float(elbos[-1] / n_bins),
               train_elbo_trace=(elbos / n_bins).tolist(),
               test_elbo_per_bin=float(te_elbos[-1] / n_te),
               fit_seconds=t_fit,
               n_params=n_params(d["counts"].shape[2], D, spec["K"], Utr[0].shape[1], feedthrough),
               **m)
    extra = dict(test_idx=test_idx, mu_heldout=mu,
                 x_full=np.stack(q_full.mean_continuous_states),
                 x_heldin=np.stack(q_in.mean_continuous_states))
    if spec["K"] > 1:
        extra["z_full"] = np.stack(q_full.mean_discrete_states)
        extra["z_heldin"] = np.stack(q_in.mean_discrete_states)
    return res, model, extra


def select_D(d, fold, train_idx, Ds, seeds, num_iters):
    path = OUT / f"dsel_fold{fold}.json"
    if path.exists():
        return json.loads(path.read_text())["best_D"]
    itr, iva = inner_split(d, train_idx, seed=fold)
    rows = []
    for D in Ds:
        best = None
        for s in seeds:
            r, _, _ = fit_and_eval(d, itr, iva, "M2", D, s, num_iters)
            rows.append(dict(D=D, seed=s, val_bps=r["bits_per_spike"], train_elbo=r["train_elbo_per_bin"]))
            if best is None or r["train_elbo_per_bin"] > best["train_elbo_per_bin"]:
                best = r
        log(f"  fold {fold} D-select: D={D} inner-val bits/spike={best['bits_per_spike']:.4f}")
    by_D = {D: max((r for r in rows if r["D"] == D), key=lambda r: r["train_elbo"])["val_bps"] for D in Ds}
    best_D = int(max(by_D, key=by_D.get))
    path.write_text(json.dumps(dict(best_D=best_D, by_D=by_D, rows=rows), indent=2))
    log(f"  fold {fold}: selected D={best_D}")
    return best_D


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["M0", "M1", "M2"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--D", type=int, default=None, help="fixed latent dim (skips selection)")
    ap.add_argument("--select-D", action="store_true")
    ap.add_argument("--Ds", nargs="+", type=int, default=[2, 4, 6, 8])
    ap.add_argument("--select-seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--num-iters", type=int, default=50)
    ap.add_argument("--feedthrough", action="store_true")
    ap.add_argument("--out", default="cv", help="output folder under results/ (default: cv)")
    a = ap.parse_args()
    OUT = C.RESULTS_DIR / a.out

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    d = data.load()
    folds = outer_folds(d)
    np.savez(OUT / "splits.npz", **{f"test{f}": te for f, (_, te) in enumerate(folds)})
    log(f"=== run_cv {vars(a)}")

    for f in a.folds:
        tr, te = folds[f]
        D = a.D if a.D is not None else select_D(d, f, tr, a.Ds, a.select_seeds, a.num_iters)
        for m in a.models:
            for s in a.seeds:
                tag = f"{m}{'_ft' if a.feedthrough else ''}_D{D}_fold{f}_seed{s}"
                if (OUT / f"{tag}.json").exists():
                    log(f"skip {tag} (exists)"); continue
                t0 = time.time()
                res, model, extra = fit_and_eval(d, tr, te, m, D, s, a.num_iters, a.feedthrough)
                res["fold"] = f
                (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
                np.savez_compressed(OUT / f"{tag}.npz", **extra)
                with open(OUT / "models" / f"{tag}.pkl", "wb") as fh:
                    pickle.dump(model, fh)
                log(f"{tag}: bits/spike={res['bits_per_spike']:.4f} (mu2 {res['bits_per_spike_mu2']:.4f}) "
                    f"R2={res['r2_sqrt']:.3f} psthR2={res['r2_rate_psth']:.3f} "
                    f"testELBO/bin={res['test_elbo_per_bin']:.3f} trainELBO/bin={res['train_elbo_per_bin']:.3f} "
                    f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
