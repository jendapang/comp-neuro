# Are switching dynamics needed to explain area 2 responses to passive arm perturbations?

Model comparison on the NLB **Area2_Bump** dataset (macaque somatosensory area 2): does a
mechanical bump act as an **input** to a fixed linear dynamical system, or does it **change the
dynamics**? We compare an input-driven LDS (with measured force as input) against an
input-driven switching LDS (SLDS), and use a synthetic null (SLDS fitted to data simulated from the
LDS) to test whether inferred switches are an artifact.

## Setup

```bash
conda create -p .env python=3.10 -y
.env/bin/python -m pip install "numpy<2" cython
.env/bin/python -m pip install --no-build-isolation -r requirements.txt
.env/bin/python -m pip install --no-deps nlb-tools==0.0.4   # pins an old pandas; see requirements.txt
```

Troubleshooting:
- If building `ssm` fails with clang errors and the repo path contains a space (e.g. macOS
  "Application Support"), create the env at a path without spaces and symlink it:
  `conda create -p /tmp/env310 python=3.10 -y && ln -s /tmp/env310 .env`.

Data: download `sub-Han_desc-train_behavior+ecephys.nwb` from
[DANDI 000127](https://dandiarchive.org/dandiset/000127) and put it (or a symlink to it) in `data/`.

## Reproduce

All scripts write to `results/`, and each fit is saved as soon as it finishes, so runs can be
interrupted and resumed. Approximate times are with 5–10 parallel processes on a laptop.

```bash
# 1. Align, bin, apply exclusions; prints the data summary (~1 min)
.env/bin/python -m scripts.prepare_data

# 2. Cross-validated fits, M0–M3 (D = 6 latent dims, 3 seeds, 150 EM iterations) (~45 min)
#    The committed results use D = 6 in every fold. Note: inner-validation D selection
#    (--select-D, over D in {2,4,6,8}) at 150 iterations picks D = 8 in every fold
#    (fold 0: D6 0.118 vs D8 0.128 bits/spike), so --select-D does NOT reproduce these results
#    (the D = 8 ladder is run separately as a robustness check in step 7).
for f in 0 1 2 3 4; do
  .env/bin/python -m scripts.run_cv --models M0 M1 M2 M3 M3_K3 --folds $f --seeds 0 1 2 --D 6 --num-iters 150 &
done; wait

# 3. Onset-forecast metric for every saved model (~5 min)
.env/bin/python -m scripts.run_forecast

# 4. Synthetic null: 10 datasets simulated from each fold's best M2, all 5 folds = 50 datasets
#    (each fold uses its own generator and split; fold 0 reproduces the original 10-dataset null)
for j in 0 1 2 3 4 5 6 7 8 9; do
  .env/bin/python -m scripts.run_null --datasets $j --folds 0 1 2 3 4 --seeds 0 1 2 --num-iters 150 &
done; wait

# 5. Regime comparison (real vs null): refit/pickle the selected null SLDS, then analyse
.env/bin/python -m scripts.refit_null_models --datasets 0 1 2 3 4 5 6 7 8 9
.env/bin/python -m scripts.analyze_regimes

# 6. Tables, null p-values and figures (no fitting)
.env/bin/python -m scripts.summarize
.env/bin/python -m scripts.null_stats
.env/bin/python make_figures.py

# 7. (Optional, ~1 h) Robustness check at the nested-selected D: inner-validation selection over
#    D in {2,4,6,8} picks D = 8 in every fold; refit the whole ladder there, in a separate
#    results folder, then forecast and summarise (the report's robustness section; writes
#    results/summary_D8_*.csv)
for f in 0 1 2 3 4; do
  .env/bin/python -m scripts.run_cv --models M0 M1 M2 M3 M3_K3 --folds $f --seeds 0 1 2 --select-D --num-iters 150 --out robustness_D8/cv &
done; wait
.env/bin/python -m scripts.run_forecast --cv robustness_D8/cv --out robustness_D8/forecast
.env/bin/python -m scripts.summarize --cv robustness_D8/cv --forecast robustness_D8/forecast --tag D8
```

## Figures

`make_figures.py` regenerates every report figure from cached results without refitting
(`make_figures.py fig3` makes one figure). Output goes to `figures/` (PNG + PDF);
`FIG_SCALE=1.45 .env/bin/python make_figures.py` writes the larger-text talk versions to `figures/talk/`.
Fitted models and per-fit outputs are not committed, so figures 3–5 need steps 2–5 to have been run first.

Reproducibility: fits, co-smoothing scores, LDS forecasts, the synthetic null and the regime
analysis are deterministic given the seeds. SLDS forecast scores from `run_forecast` (M3, M3_K3)
vary slightly between runs (about ±0.002 bits/spike on 5-fold means), because ssm initialises
the pre-onset posterior with an unseeded random draw; conclusions do not depend on this.

| Figure | Content | Code | Needs (steps above) |
|---|---|---|---|
| Fig 1 | Force, hand speed, example units, PCA trajectories | `make_figures.py:fig1` | `results/data.npz` (1) |
| Fig 2 | Model schematic, model ladder, metrics | `src/fig2_schematic.py` | nothing |
| Fig 3 | Model comparison (forecast, co-smoothing, SLDS − LDS vs null) | `src/figs_results.py:fig3` | `results/cv`, `results/forecast`, `results/null` (2–4) |
| Fig 4 | Switch timing, real vs null | `src/figs_results.py:fig4` | `results/data.npz`, `results/cv`, `results/null` (1, 2, 4) |
| Fig 5 | Regime dynamics, real vs null | `src/figs_results.py:fig5` | `results/data.npz`, `results/regimes.json`, `results/regimes.npz` (1, 5) |

## Layout

| Path | Contents |
|---|---|
| `src/config.py` | Window (−200 to +400 ms), 20 ms bins, exclusion thresholds |
| `src/data.py` | Loading, alignment (bump onset / movement onset), binning, exclusions |
| `src/models.py` | Model ladder M0–M3, input design, parameter counts |
| `src/evaluate.py` | CV splits, co-smoothing (held-out neurons), bits/spike, R² |
| `src/forecast.py` | Onset forecast: infer state before onset, roll dynamics forward with inputs |
| `src/switches.py` | Switch definition and timing statistics |
| `src/figs_results.py`, `make_figures.py` | Figures from cached results |
| `scripts/` | Entry points for each step above |

## Models

| Model | Dynamics | Inputs |
|---|---|---|
| M0 | one LDS | none |
| M1 | one LDS | bump-onset and movement-onset impulses, each × (1, cos θ, sin θ) |
| M2 | one LDS | M1 + measured force (fx, fy) time series |
| M3 | SLDS, K = 2 (and 3) | same as M2 |

Gaussian observations on √(spike counts); inputs enter the latent dynamics only (no direct
input-to-neuron term). Fit with Laplace-EM in `ssm`.
