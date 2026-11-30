"""Model definitions (ssm), input design, and parameter counting.

Model ladder (all Gaussian observations on sqrt spike counts):
  M0  LDS, no inputs
  M1  LDS + onset inputs (separate bump-onset and movement-onset impulse channels,
      each also multiplied by cos/sin of direction)
  M2  M1 + measured force (fx, fy) as a time-series input        <- main baseline
  M3  SLDS with K regimes and the same inputs as M2

Inputs enter the latent dynamics only (x_t = A x_{t-1} + B u_t + b); the default
ssm feedthrough term y = Cx + F u + d is disabled (F = 0) unless feedthrough=True.
"""
import copy

import autograd.numpy as anp
import numpy as np
import numpy.random as npr
import ssm
from ssm.emissions import GaussianEmissions
from ssm.regression import fit_linear_regression

MODELS = {
    "M0": dict(K=1, inputs="none"),
    "M1": dict(K=1, inputs="onset"),
    "M2": dict(K=1, inputs="onset_force"),
    "M3": dict(K=2, inputs="onset_force"),
    "M3_K3": dict(K=3, inputs="onset_force"),
}

INPUT_NAMES = {
    "none": [],
    "onset": ["bump_onset", "bump_onset*cos", "bump_onset*sin",
              "move_onset", "move_onset*cos", "move_onset*sin"],
}
INPUT_NAMES["onset_force"] = INPUT_NAMES["onset"] + ["force_x", "force_y"]


# --------------------------------------------------------------------------- inputs
def build_inputs(d, kind, force_scale=1.0):
    """Return list of (T, M) input arrays, one per trial."""
    n, T = d["counts"].shape[:2]
    if kind == "none":
        return [np.zeros((T, 0)) for _ in range(n)]
    onset_bin = int(np.argmin(np.abs(d["t_bins"] - d["bin_ms"] / 2)))  # bin covering [0, bin_ms)
    th = np.deg2rad(d["direction"])
    U = np.zeros((n, T, len(INPUT_NAMES[kind])))
    for i in range(n):
        c = 0 if d["passive"][i] else 3
        U[i, onset_bin, c:c + 3] = [1.0, np.cos(th[i]), np.sin(th[i])]
    if kind == "onset_force":
        U[:, :, 6:8] = d["force"] / force_scale
    return list(U)


def force_scale_from(d, train_idx):
    return float(d["force"][train_idx].std())


# --------------------------------------------------------------------------- emissions
class GaussianEmissionsNoFeedthrough(GaussianEmissions):
    """Gaussian emissions y = C x + d + noise, with no direct input term (F fixed at 0)."""

    def __init__(self, N, K, D, M=0, single_subspace=True, **kwargs):
        super().__init__(N, K, D, M=M, single_subspace=single_subspace, **kwargs)
        self.Fs = np.zeros_like(self.Fs)

    def initialize(self, datas, inputs=None, masks=None, tags=None):
        zero_inputs = [np.zeros((x.shape[0], self.M)) for x in datas]
        super().initialize(datas, inputs=zero_inputs, masks=masks, tags=tags)
        self.Fs = np.zeros_like(self.Fs)

    def m_step(self, discrete_expectations, continuous_expectations,
               datas, inputs, masks, tags, **kwargs):
        assert self.single_subspace
        Xs = [np.asarray(x) for x in continuous_expectations]
        C, d, Sigma = fit_linear_regression(
            Xs, datas, prior_ExxT=1e-4 * np.eye(self.D + 1),
            prior_ExyT=np.zeros((self.D + 1, self.N)))
        self.Cs = C[None, :, :self.D]
        self.ds = d[None, :]
        self.inv_etas = np.log(np.diag(Sigma))[None, :]
        self.Fs = np.zeros_like(self.Fs)


def make_model(N, D, K, M, feedthrough=False):
    em = GaussianEmissions(N, K, D, M=M) if feedthrough else GaussianEmissionsNoFeedthrough(N, K, D, M=M)
    if K == 1:
        return ssm.LDS(N, D, M=M, emissions=em)
    return ssm.SLDS(N, K, D, M=M, emissions=em, transitions="standard", dynamics="gaussian")


def fit_model(datas, inputs, D, K, seed, num_iters=50, feedthrough=False):
    npr.seed(seed)
    M = inputs[0].shape[1]
    model = make_model(datas[0].shape[1], D, K, M, feedthrough)
    elbos, q = model.fit(datas, inputs=inputs, method="laplace_em",
                         variational_posterior="structured_meanfield",
                         num_iters=num_iters, initialize=True, verbose=0)
    return model, np.asarray(elbos), q


def posterior(model, datas, inputs, num_iters=25):
    elbos, q = model.approximate_posterior(datas, inputs=inputs, method="laplace_em",
                                           variational_posterior="structured_meanfield",
                                           num_iters=num_iters, verbose=0)
    return np.asarray(elbos), q


def submodel(model, keep):
    """Copy of `model` whose emissions only cover neurons `keep` (bool mask)."""
    sub = copy.deepcopy(model)
    em = sub.emissions
    Cs, Fs, ds, inv = em.Cs[:, keep], em.Fs[:, keep], em.ds[:, keep], em.inv_etas[:, keep]
    em.N = int(keep.sum())          # set N first: the Cs setter checks shapes against N
    em.Cs, em.Fs, em.ds, em.inv_etas = Cs, Fs, ds, inv
    sub.N = em.N
    return sub


# --------------------------------------------------------------------------- params
def n_params(N, D, K, M, feedthrough=False):
    """Free parameter count. Per regime: A (D^2), B (D*M), b (D), Q (D(D+1)/2),
    initial mean/cov (D + D(D+1)/2). Transitions: K(K-1) + (K-1) initial probs.
    Emissions (shared): C (N*D), d (N), diagonal R (N), plus F (N*M) with feedthrough."""
    cov = D * (D + 1) // 2
    dyn = K * (D * D + D * M + D + cov + D + cov)
    trans = K * (K - 1) + (K - 1)
    emis = N * D + 2 * N + (N * M if feedthrough else 0)
    return dict(dynamics=dyn, transitions=trans, emissions=emis, total=dyn + trans + emis)
