"""Onset-forecast metric: can fixed dynamics + known inputs generate the post-onset response?

For each test trial:
  1. Infer the latent state from pre-onset data only (bins with t < 0, all neurons).
  2. Run the fitted model forward from the last pre-onset bin using only its dynamics and the
     known inputs (onset impulses, force); no post-onset neural data is used.
     Forward runs are Monte Carlo samples of (z_t, x_t), so LDS and SLDS are treated identically.
  3. Score the predicted post-onset activity of ALL neurons against the observed spikes.

Predicted rate per bin: E[y] = E[(C x + d)^2] + sigma^2 (Gaussian on sqrt counts), averaged over samples.
"""
import numpy as np

from .evaluate import bits_per_spike, r2
from .models import posterior


def _params(model):
    dyn = model.dynamics
    P = model.transitions.transition_matrix if model.K > 1 else np.ones((1, 1))
    Ls = np.linalg.cholesky(dyn.Sigmas + 1e-9 * np.eye(dyn.D))
    em = model.emissions
    return dyn.As, dyn.Vs, dyn.bs, Ls, P, em.Cs[0], em.ds[0], np.exp(em.inv_etas[0])


def forecast(model, X, U, onset_bin, n_samples=200, seed=0):
    """X, U: lists of (T, N) sqrt-count and (T, M) input arrays for test trials.
    Returns predicted rates (n, T - onset_bin, N), predicted sqrt means, and the pre-onset
    discrete-state probabilities (n, K)."""
    rng = np.random.default_rng(seed)
    As, Vs, bs, Ls, P, Cm, dv, sig2 = _params(model)
    K, D = As.shape[0], As.shape[1]
    _, q = posterior(model, [x[:onset_bin] for x in X], [u[:onset_bin] for u in U])
    T = X[0].shape[0]
    H = T - onset_bin
    rates = np.zeros((len(X), H, Cm.shape[0]))
    mus = np.zeros_like(rates)
    z_pre = np.zeros((len(X), K))
    for i, (u, xs) in enumerate(zip(U, q.mean_continuous_states)):
        pz = q.mean_discrete_states[i][-1] if K > 1 else np.ones(1)
        z_pre[i] = pz
        x = np.repeat(xs[-1][None], n_samples, 0)
        z = rng.choice(K, size=n_samples, p=pz / pz.sum())
        for h in range(H):
            t = onset_bin + h
            if K > 1:
                cum = np.cumsum(P[z], axis=1)
                z = (rng.random(n_samples)[:, None] > cum).sum(1).clip(max=K - 1)
            noise = np.einsum("sij,sj->si", Ls[z], rng.standard_normal((n_samples, D)))
            x = np.einsum("sij,sj->si", As[z], x) + Vs[z] @ u[t] + bs[z] + noise
            m = x @ Cm.T + dv
            rates[i, h] = (m ** 2).mean(0) + sig2
            mus[i, h] = m.mean(0)
    return rates, mus, z_pre


def score(rates, mus, counts_post, sqrt_post, lam_null, groups):
    """bits/spike and R^2 over all neurons and post-onset bins, overall and per group label."""
    out = dict(bits_per_spike=float(bits_per_spike(counts_post, rates, lam_null)),
               r2_sqrt=float(r2(sqrt_post, mus)))
    for g in np.unique(groups):
        m = groups == g
        out[f"bits_per_spike_{g}"] = float(bits_per_spike(counts_post[m], rates[m], lam_null))
        out[f"r2_sqrt_{g}"] = float(r2(sqrt_post[m], mus[m]))
    return out


def psth_baseline(counts_train, strata_train, counts_test, strata_test):
    """Non-dynamical reference: predict each test trial by the training mean of its condition."""
    lam = np.zeros(counts_test.shape)
    for s in np.unique(strata_test):
        lam[strata_test == s] = counts_train[strata_train == s].mean(0)
    return np.maximum(lam, 1e-3)
