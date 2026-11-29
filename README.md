# Congestion or Temperature?

Code and data for the paper:

> **Congestion or Temperature? Expert Routing as a Mean-Field Game, Tested Across Mixture-of-Experts Training**
> Charafeddine Mouzouni. April 2026; revised November 2026 (v2). arXiv:2604.04230.

> **Note on v2.** Version 1 was titled *Three Phases of Expert Routing* and reported that the congestion coefficient of OLMoE-1B-7B rises from 14 to 36–39 and then relaxes from 27 to 9 during training. That trajectory came from an estimator that is not invariant to a common shift of the gate logits. It is withdrawn, together with every result derived from the same estimator. See [CHANGELOG-v2.md](CHANGELOG-v2.md).

## Summary

We model MoE routing as a mean-field congestion game and fit it to 14 public training checkpoints of OLMoE-1B-7B.

- **Confounded parameters.** Near balanced load, the game's equilibrium agrees to first order with softmax routing at temperature λ + γ/M.
- **No use for congestion in the data.** With a temperature fitted alongside γ, no positive congestion improves the L1 fit by more than 0.002: the constrained fit returns γ = 0 in 223 of 224 layer-checkpoints. This is a boundary solution, so congestion is not identified, which is different from showing it absent.
- **What training changes.** The effective temperature that maps mean gate logits to loads falls from 0.95 to 0.90 by step 25K, then rises to 1.08 at the released model (inverse temperature 1.05 → 1.11 → 0.92). Dispatch balance barely moves.

## Repository structure

```
moe/                      Core solver library (equilibrium, theory)
experiments/
  exp13_extract_logits.py      Per-token gate logits for the 14 checkpoints (needs the HF model cache)
  exp13_invariant_refit.py     Shift-invariant fits: raw-logit equilibrium, one-step residual, temperature, joint
  exp13_synthetic_recovery.py  Synthetic recovery test (generator included)
  exp13_routing_stats.py       Routing statistics (dispatch entropy, max-violation, logit spreads)
  exp13_static_main_cache.py   Held-out comparison at convergence, from cached logits
  exp13_static_check.py        Same on the 119-text corpus; needs the released model and was not run for v2 (the paper uses exp13_static_main_cache)
  exp13_kappa_profile.py       Is congestion identified once a temperature is free? (constrained/unconstrained joint fits)
  exp13_prop23_check.py        Numerical check of Proposition 2.3 (congestion vs temperature)
  exp13_unimodality.py         Non-unimodality of the one-step residual (Theorem 3.2(iii))
  exp3b..exp12, aws_*          v1 scripts. SUPERSEDED: they use the normalised estimator q/mean|q|.
results/
  exp13_*.json                 v2 results
  exp13_logits/                Cached per-token gate logits of the 14 checkpoints (20 MB): reproduces v2 without running the model
  (other files)                v1 results, kept for reference
figures/fig_dynamics_v3.py     Figure 1 of v2 (the other figure scripts are v1)
paper/                         LaTeX source, figure, arXiv tarball; v1 PDF kept as main_v1_backup.pdf
```

## Reproducing v2

The cached gate logits are in `results/exp13_logits/`, so the model is needed only to re-extract them.

```bash
pip install torch transformers accelerate numpy scipy matplotlib scikit-learn tqdm
# optional, re-extract the logits (~5 min per checkpoint on CPU, downloads the 14 OLMoE checkpoints):
# python -m experiments.exp13_extract_logits results/exp13_logits
python -m experiments.exp13_invariant_refit results/exp13_logits      # Table 2
python -m experiments.exp13_synthetic_recovery                         # Table 1
python -m experiments.exp13_routing_stats results/exp13_logits         # Section 4.4, Figure 1c
python -m experiments.exp13_kappa_profile results/exp13_logits        # Section 4.2, identifiability (~1 h)
python -m experiments.exp13_static_main_cache results/exp13_logits     # Table 3
python -m experiments.exp13_prop23_check                               # Proposition 2.3, numerical check
python -m experiments.exp13_unimodality                                # Theorem 3.2(iii)
python figures/fig_dynamics_v3.py                                      # Figure 1
cd paper && pdflatex main.tex && pdflatex main.tex
```

**Before fitting a model to router outputs**, check the estimator against the router's symmetries. Add a constant to every gate logit and refit: routing does not change, so the estimate should not either.

## Citation

```bibtex
@article{mouzouni2026congestion,
  title={Congestion or Temperature? Expert Routing as a Mean-Field Game, Tested Across Mixture-of-Experts Training},
  author={Mouzouni, Charafeddine},
  journal={arXiv preprint arXiv:2604.04230},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE).
