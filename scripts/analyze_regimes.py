"""What differs between the two SLDS regimes?

For each K=2 SLDS (real data: best-ELBO seed per fold; null: best seed per simulated dataset):
  * Orient regimes: "A" = the regime that dominates before onset, "B" = the other.
  * Eigenvalues of A_k -> time constants tau = -dt / ln|lambda| and rotation frequencies.
  * Decompose what the switch does on the visited test-trial states. In regime B the latent update is
        f_B(x, u) = A_B x + V_B u + b_B   vs   f_A(x, u) = A_A x + V_A u + b_A
    so f_B - f_A = (A_B - A_A) x  [dynamics]  +  (V_B - V_A) u  [input gain]  +  (b_B - b_A)  [offset].
    Each term is mapped to neural space with C (sqrt-count units, basis-invariant) and summarised as
    RMS over bins assigned to regime B and over neurons.
  * Occupancy of regime B over time, passive vs active test trials.
Writes results/regimes.json and results/regimes.npz (used by Fig 5).
"""
import src  # noqa: F401
import json
import pickle

import numpy as np

from src import config as C
from src import data
from src.evaluate import outer_folds
from src.figs_results import load_cv, load_null
from src.models import MODELS, build_inputs, force_scale_from

DT = 20.0


def eig_summary(A):
    lam = np.linalg.eigvals(A)
    mag = np.abs(lam)
    tau = np.where(mag < 1, -DT / np.log(np.clip(mag, 1e-9, 0.999999)), np.inf)
    freq = np.abs(np.angle(lam)) / (2 * np.pi * DT / 1000.0)
    return lam, tau, freq


def analyze(model, Z, X, U, passive, t_bins):
    """Z: (n,T,2) posteriors, X: (n,T,D) posterior mean latents, U: list of (T,M) inputs."""
    pre = t_bins < 0
    pB_pre = Z[:, pre, 1].mean()
    a, b = (0, 1) if pB_pre < 0.5 else (1, 0)
    dyn = model.dynamics
    Cm = model.emissions.Cs[0]
    As, Vs, bs = dyn.As, dyn.Vs, dyn.bs
    zmap = Z.argmax(-1)
    terms = {"dynamics": [], "input_gain": [], "offset": [], "total": [], "step": []}
    for i in range(len(X)):
        for t in range(1, X.shape[1]):
            if zmap[i, t] != b:
                continue
            x0, u = X[i, t - 1], U[i][t]
            dA = (As[b] - As[a]) @ x0
            dV = (Vs[b] - Vs[a]) @ u
            db = bs[b] - bs[a]
            terms["dynamics"].append(Cm @ dA)
            terms["input_gain"].append(Cm @ dV)
            terms["offset"].append(Cm @ db)
            terms["total"].append(Cm @ (dA + dV + db))
            terms["step"].append(Cm @ (X[i, t] - x0))
    rms = {k: float(np.sqrt(np.mean(np.square(v)))) if v else np.nan for k, v in terms.items()}
    # fixed points of each regime with zero input
    D = As.shape[1]
    fp = {}
    for name, k in (("A", a), ("B", b)):
        try:
            fp[name] = np.linalg.solve(np.eye(D) - As[k], bs[k])
        except np.linalg.LinAlgError:
            fp[name] = np.full(D, np.nan)
    occ = {"passive": Z[passive][..., b].mean(0), "active": Z[~passive][..., b].mean(0)}
    lamA, tauA, frA = eig_summary(As[a]); lamB, tauB, frB = eig_summary(As[b])
    return dict(
        rms=rms, n_bins_B=len(terms["total"]),
        rel_A_change=float(np.linalg.norm(As[b] - As[a]) / np.linalg.norm(As[a])),
        fixed_point_shift_neural=float(np.sqrt(np.mean((Cm @ (fp["B"] - fp["A"])) ** 2))),
        eig_A=lamA, eig_B=lamB, tau_A=tauA, tau_B=tauB, freq_A=frA, freq_B=frB,
        max_abs_eig_A=float(np.abs(lamA).max()), max_abs_eig_B=float(np.abs(lamB).max()),
        occ_passive=occ["passive"], occ_active=occ["active"],
    )


def main():
    d = data.load()
    folds = outer_folds(d)
    t = d["t_bins"]
    _, sel = load_cv()
    _, nsel = load_null()
    out = {"real": [], "null": [], "m2_eigs": []}

    for _, r in sel[sel.model == "M3"].sort_values("fold").iterrows():
        tag = f"M3_D{r.D}_fold{r.fold}_seed{r.seed}"
        model = pickle.load(open(C.RESULTS_DIR / "cv" / "models" / f"{tag}.pkl", "rb"))
        z = np.load(C.RESULTS_DIR / "cv" / f"{tag}.npz")
        tr, te = folds[r.fold]
        U = build_inputs(d, MODELS["M3"]["inputs"], force_scale_from(d, tr))
        res = analyze(model, z["z_full"], z["x_full"], [U[i] for i in te], d["passive"][te], t)
        res.update(fold=int(r.fold), tag=tag)
        out["real"].append(res)
        m2 = sel[(sel.model == "M2") & (sel.fold == r.fold)].iloc[0]
        m2model = pickle.load(open(C.RESULTS_DIR / "cv" / "models" /
                                   f"M2_D{m2.D}_fold{m2.fold}_seed{m2.seed}.pkl", "rb"))
        out["m2_eigs"].append(np.linalg.eigvals(m2model.dynamics.As[0]))

    if nsel is not None:
        U_by_fold = {}
        for _, r in nsel[nsel.model == "M3"].sort_values(["fold", "dataset"]).iterrows():
            tr, te = folds[int(r.fold)]
            if r.fold not in U_by_fold:
                U_by_fold[r.fold] = build_inputs(d, MODELS["M3"]["inputs"], force_scale_from(d, tr))
            U = U_by_fold[r.fold]
            tag = f"sim{r.dataset}_M3_D{r.D}_fold{r.fold}_seed{r.seed}"
            z = np.load(C.RESULTS_DIR / "null" / f"{tag}.npz")
            model = pickle.load(open(C.RESULTS_DIR / "null" / "models" / f"{tag}.pkl", "rb"))
            res = analyze(model, z["z_full"], z["x_full"], [U[i] for i in te], d["passive"][te], t)
            res.update(dataset=int(r.dataset), fold=int(r.fold), tag=tag)
            out["null"].append(res)

    # ---- print summary
    for name, R in (("REAL DATA (M3, K=2, best seed per fold)", out["real"]),
                    ("SYNTHETIC NULL (M3 fitted to data simulated from M2, best seed per dataset)", out["null"])):
        if not R:
            continue
        print(name)
        for k in ["dynamics", "input_gain", "offset", "total", "step"]:
            v = [r["rms"][k] for r in R]
            print(f"  RMS neural-space contribution [{k:10s}] {np.mean(v):.4f} ± {np.std(v) / np.sqrt(len(v)):.4f}")
        print(f"  ||A_B - A_A|| / ||A_A||: {np.mean([r['rel_A_change'] for r in R]):.3f} "
              f"(each {[round(r['rel_A_change'], 2) for r in R]})")
        print(f"  max |eig| regime A: {[round(r['max_abs_eig_A'], 3) for r in R]}")
        print(f"  max |eig| regime B: {[round(r['max_abs_eig_B'], 3) for r in R]}")
        for r in R:
            sA = np.sort(r["tau_A"])[::-1][:2]; sB = np.sort(r["tau_B"])[::-1][:2]
            print(f"    slowest tau A {np.round(sA, 0)} ms | B {np.round(sB, 0)} ms | bins in B {r['n_bins_B']}")
        print(f"  fixed-point shift (neural RMS): {[round(r['fixed_point_shift_neural'], 3) for r in R]}")
        pB = np.mean([r["occ_passive"] for r in R], 0); aB = np.mean([r["occ_active"] for r in R], 0)
        print("  P(regime B) passive, every 100 ms from -170:", np.round(pB[::5], 2))
        print("  P(regime B) active,  every 100 ms from -170:", np.round(aB[::5], 2))
    print(f"M2 max |eig| per fold: {[round(float(np.abs(e).max()), 3) for e in out['m2_eigs']]}")

    save = {}
    for i, r in enumerate(out["real"]):
        for k in ("eig_A", "eig_B", "tau_A", "tau_B", "occ_passive", "occ_active"):
            save[f"real{i}_{k}"] = r[k]
        save[f"m2_{i}_eig"] = out["m2_eigs"][i]
    for i, r in enumerate(out["null"]):
        for k in ("eig_A", "eig_B", "tau_A", "tau_B", "occ_passive", "occ_active"):
            save[f"null{i}_{k}"] = r[k]
    np.savez(C.RESULTS_DIR / "regimes.npz", **save)
    js = {g: [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in out[g]]
          for g in ("real", "null")}
    (C.RESULTS_DIR / "regimes.json").write_text(json.dumps(js, indent=1))


if __name__ == "__main__":
    main()
