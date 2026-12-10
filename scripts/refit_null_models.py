"""Refit (deterministically, same seed) and pickle the selected M3 model for each null dataset,
so regime parameters can be compared with real-data fits. Usage: --datasets 0 1 ... [--folds 0 1 ...]"""
import src  # noqa: F401
import argparse
import pickle

import numpy as np

from src import config as C
from src import data
from src.evaluate import outer_folds
from src.figs_results import load_null
from src.models import MODELS, build_inputs, fit_model, force_scale_from


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", type=int)
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="default: all folds in the null")
    a = ap.parse_args()
    d = data.load(); _, nsel = load_null()
    (C.RESULTS_DIR / "null" / "models").mkdir(exist_ok=True)
    for _, r in nsel[nsel.model == "M3"].iterrows():
        if int(r.dataset) not in a.datasets or (a.folds is not None and int(r.fold) not in a.folds):
            continue
        tag = f"sim{r.dataset}_M3_D{r.D}_fold{r.fold}_seed{r.seed}"
        out = C.RESULTS_DIR / "null" / "models" / f"{tag}.pkl"
        if out.exists():
            continue
        tr, te = outer_folds(d)[r.fold]
        counts = np.load(C.RESULTS_DIR / "null" / f"sim{r.dataset}_fold{r.fold}.npz")["counts"]
        U = build_inputs(d, MODELS["M3"]["inputs"], force_scale_from(d, tr))
        X = [np.sqrt(counts[i]).astype(float) for i in tr]
        model, elbos, _ = fit_model(X, [U[i] for i in tr], int(r.D), 2, int(r.seed), int(r.num_iters))
        print(f"{tag}: train ELBO/bin {elbos[-1] / sum(x.shape[0] for x in X):.4f} "
              f"(original {r.train_elbo_per_bin:.4f})", flush=True)
        pickle.dump(model, open(out, "wb"))


if __name__ == "__main__":
    main()
