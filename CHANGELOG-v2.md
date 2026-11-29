# Changelog: paper v1 (April 2026) to v2 (November 2026)

- **v1:** *Three Phases of Expert Routing: How Load Balance Evolves During Mixture-of-Experts Training* (arXiv:2604.04230).
- **v2:** *Congestion or Temperature? Expert Routing as a Mean-Field Game, Tested Across Mixture-of-Experts Training*.

## Summary

v1's central empirical claim was that the congestion coefficient γ of OLMoE-1B-7B rises from 14 to 36–39 early in training and then relaxes from 27 to 9 (v1 abstract; peak-to-final ≥ 4.2× in the v1 body). That claim is an artefact of the estimator, and v2 withdraws it.

The estimator divided the mean gate logits by their mean absolute value, with λ = 1. Routing is invariant to adding a constant to all gate logits; this estimator is not.

A shift-invariant re-analysis of the 14 bootstrapped checkpoints of v1 finds no use for congestion once a temperature is fitted: no positive congestion improves the L1 fit by more than 0.002. The joint fit, constrained to κ ≥ 0, returns κ = 0 in 223 of 224 layer-checkpoints. That is a boundary solution: congestion is not identified, which is different from showing it absent. What training changes is an effective temperature. v1's six dense-sample checkpoints are withdrawn, not re-analysed.

## Why the v1 estimator fails

Synthetic equilibria with known γ (M = 64). Results in `results/exp13_synthetic_recovery.json`; generator in `experiments/exp13_synthetic_recovery.py`.

| Test | v1 estimator | Shift-invariant fits |
|---|---|---|
| Noiseless, median relative error | 24.5% | 0.0% |
| Logits shifted by +0 / +0.5 / +1, true γ = 10 | 22.2 / 49.2 / 37.8 | 10.0 |
| Logits rescaled ×0.5 / ×1 / ×2, true γ = 10 | 109 / 22.2 / 0.01 | 10.0 |
| No congestion at all (plain softmax) | up to 11.5 | 0.09–1.2 |

On real OLMoE logits at step 25K, shifting every logit by +0 / +0.5 / +1 moves the v1 estimate to 31.5 / 76.0 / 46.8. The shift-invariant fits are identical at all three shifts.

## Re-analysis of the 14 OLMoE checkpoints

Results in `results/exp13_invariant_refit.json`.

- **Reproduction.** On the same 50 texts, the v1 estimator reproduces every v1 value at 13 of 14 checkpoints. At step 900K, one layer lands one grid point higher (22.2 instead of 17.0), giving 13.83 instead of 13.51. The most likely cause is half-precision differences between library versions.
- **Joint fit, softmax(τq − κμ), κ ≥ 0.** κ = 0 everywhere except the last layer at step 5K (κ = 0.22).
- **Identifiability check** (`experiments/exp13_kappa_profile.py`, `results/exp13_kappa_profile.json`; all 224 layer-checkpoints).
  - Without the constraint, the one-step objective drifts to negative κ in 223 of 224.
  - With the equilibrium objective, κ > 0 wins in 24 of 224, but the L1 gain is ≤ 0.0019.
  - Moving κ from 0 to 10 changes L1 by ≤ 0.031, below the 0.096 sampling floor.
- **Inverse temperature τ.** It rises from 1.05 at step 5K to 1.11 at step 25K, then falls (one small reversal inside the intervals), crosses 1 near step 200K, and reaches 0.92 [0.90, 0.96] at the released model. Equivalently, the effective temperature 1/τ goes 0.95 → 0.90 → 1.08 [1.04, 1.11].
- **Equilibrium fit with λ = 1 on raw logits.** This is the temperature restated. It goes from 0.35–0.9 early to 9.5 at the end, rising through late training: the opposite of v1's "relaxation".
- **What the v1 trajectory tracked.** Across 224 layer-checkpoints, log γ̂(v1) correlates with log(1/mean|q|) at r = 0.85. mean|q| is mostly the common offset of the gate logits, which routing ignores (`results/exp13_routing_stats.json`).
- **Dispatch balance.** The top-8 dispatch entropy stays between 0.905 and 0.922 at every checkpoint, and the max-violation between 3.0 and 3.4.

## Static comparison at convergence

Released model, 673 tokens split into thirds: quality, fit, held-out. Results in `results/exp13_static_main_cache.json`.

| Model | Held-out L1 |
|---|---|
| Temperature-scaled softmax | 0.205 |
| Raw-logit equilibrium | 0.209 |
| v1 estimator | 0.211 |
| softmax(q), no parameter | 0.215 |
| Uniform load | 0.338 |
| Sampling floor | 0.096 |

The 119-text corpus of v1 was not re-run: the local model cache had been deleted, and re-running needs a ~14 GB download. v1's temperature baseline on that corpus (0.200, floor 0.081) is consistent with these results.

## Theory

- **New Proposition 2.3 (congestion acts as temperature).** Near uniform load, the equilibrium agrees with softmax(q/(λ + γ/M)) to first order. Numerically (`experiments/exp13_prop23_check.py`), the median L1 gap is 0.002–0.011 at quality spread 0.4 and 0.012–0.043 at spread 0.8, for γ in [2, 60].
- **Identification theorem corrected.**
  - The residual is not unimodal in general: a counterexample is given, and 43 of 2,000 random instances have several local minima (`experiments/exp13_unimodality.py`, `results/exp13_unimodality.json`).
  - Attainment of the minimum in Definition 3.1 is now argued: R(0) ≤ 2(1 − min μ) = lim R.
  - The limit as γ → ∞ is 2(1 − min μ), not 2.
  - Continuity of the minimiser is replaced by upper hemicontinuity.

## Withdrawn

All of these used the v1 estimator:

- the "three phases" (or "rise and relaxation") trajectory of γ;
- the OpenMoE-8B trajectory;
- the annealing checkpoints;
- the dense-series and quality-estimator robustness checks;
- the γ/γ_c margins;
- the Switch cross-architecture table;
- the implicit/explicit balance decomposition ("13×");
- the empirical multi-type fits;
- the ε_l fit-error correlation and the ε_l range (0.58–1.73, from v1's exp9 on 301 tokens; it measures an L1 load gap, not the logit spread the theorem uses).

## Other changes
- **Logit cache released.** `results/exp13_logits/` (20 MB, 14 files) makes every v2 number reproducible without running the model.

- **Citation removed.** One v1 citation (arXiv:2512.03915) could not be verified. The sentence it supported now stands without it.
- **v1 scripts annotated.** Every v1 script that uses the normalised estimator carries a comment pointing to `exp13_*`.
- **v1 figure scripts superseded.** `figures/fig_dynamics.py`, `fig_dynamics_v2.py` and `fig_robustness.py` are replaced by `figures/fig_dynamics_v3.py`.

## Limitation added
- A balance pressure internalised during training would be absorbed into the mean logits themselves, so a zero residual congestion does not show that the router has internalised none.

## Unchanged

- the congestion-game model;
- existence and uniqueness of the equilibrium;
- the multi-type equilibrium theorem;
- the scope bounds: anti-concentration, contraction, top-K, per-layer decomposition.
