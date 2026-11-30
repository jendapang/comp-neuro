"""Cross-validation splits and co-smoothing metrics."""
import numpy as np
from scipy.special import gammaln
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from . import config as C


def strata(d):
    return d["passive"].astype(int) * 1000 + d["direction"].astype(int)


def outer_folds(d, n_splits=5, seed=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(d["passive"])), strata(d))]


def inner_split(d, train_idx, val_frac=0.2, seed=0):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    a, b = next(sss.split(np.zeros(len(train_idx)), strata(d)[train_idx]))
    return train_idx[a], train_idx[b]


def poisson_ll(y, lam):
    lam = np.maximum(lam, 1e-9)
    return np.sum(y * np.log(lam) - lam - gammaln(y + 1))


def bits_per_spike(y, lam, lam_null):
    """NLB-style: (LL_model - LL_null) / (n_spikes * ln 2), pooled over neurons and bins."""
    return (poisson_ll(y, lam) - poisson_ll(y, np.broadcast_to(lam_null, y.shape))) / (y.sum() * np.log(2))


def r2(y, yhat):
    """Variance-weighted R^2 pooled over neurons (per-neuron mean subtracted)."""
    y = y.reshape(-1, y.shape[-1]); yhat = yhat.reshape(-1, yhat.shape[-1])
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()


def cosmooth(model, sqrt_test, counts_test, inputs_test, heldout, lam_null, num_iters=25):
    """Infer latents from held-in neurons, predict held-out neurons.

    Returns metrics dict and the posterior over latents (from held-in neurons).
    Rates for the Poisson metric use the model's implied mean of y = s^2 with s ~ N(mu, sigma^2):
    E[y] = mu^2 + sigma^2 (main), and mu^2 alone (reported for reference).
    """
    from .models import posterior, submodel
    sub = submodel(model, ~heldout)
    datas_in = [s[:, ~heldout] for s in sqrt_test]
    elbos, q = posterior(sub, datas_in, inputs_test, num_iters=num_iters)
    em = model.emissions
    Co, do = em.Cs[0][heldout], em.ds[0][heldout]
    Fo = em.Fs[0][heldout]
    sig2 = np.exp(em.inv_etas[0][heldout])
    mu = np.stack([x @ Co.T + u @ Fo.T + do for x, u in zip(q.mean_continuous_states, inputs_test)])
    y = counts_test[..., heldout]
    lam = mu ** 2 + sig2
    out = dict(
        bits_per_spike=float(bits_per_spike(y, lam, lam_null)),
        bits_per_spike_mu2=float(bits_per_spike(y, np.maximum(mu, 0) ** 2, lam_null)),
        r2_sqrt=float(r2(np.stack(sqrt_test)[..., heldout], mu)),
        r2_rate_psth=None,
    )
    return out, q, mu


def psth_r2(y, yhat, groups):
    """R^2 of condition-averaged held-out rates (per group label)."""
    ys, yh = [], []
    for g in np.unique(groups):
        ys.append(y[groups == g].mean(0)); yh.append(yhat[groups == g].mean(0))
    return float(r2(np.stack(ys), np.stack(yh)))
