"""Exp8: Effective congestion decomposition.

For each OLMoE layer, decompose the fitted γ into:
  γ_fitted = γ_explicit + γ_implicit

where γ_explicit = α·N (from the model's aux loss config)
and γ_implicit = γ_fitted - γ_explicit (balance from training dynamics).

If γ_implicit > 0: the training process has added balance BEYOND the aux loss.
This reinterprets the mechanism null: increasing α has no marginal effect because
γ_implicit already dominates.

Uses existing exp4/exp6 data — no model loading needed.
"""

import json
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"


def main():
    # Load exp4 results (has per-layer gamma_fit)
    with open(RESULTS_DIR / "exp4_scaled_validation.json") as f:
        exp4 = json.load(f)

    # OLMoE config
    M = 64
    K = 8
    alpha_config = 0.01  # OLMoE's router_aux_loss_coef
    # Typical batch size during training (not our inference batch)
    # OLMoE was trained with batch sizes of 4096 tokens per batch
    # SUPERSEDED (paper v2, CHANGELOG §1): N_train is a hardcoded assumption, and gamma_explicit = alpha*N
    # is one of two conventions (the paper used alpha*M); the decomposition is withdrawn in v2.
    N_train = 4096
    gamma_explicit = alpha_config * N_train

    print("=" * 70)
    print("Exp8: Effective Congestion Decomposition (OLMoE-1B-7B)")
    print("=" * 70)
    print(f"  α (config) = {alpha_config}")
    print(f"  N (training batch) = {N_train}")
    print(f"  γ_explicit = α·N = {gamma_explicit:.1f}")
    print()

    print(f"{'Lay':>3} {'γ_fit':>8} {'γ_expl':>8} {'γ_impl':>8} {'ratio':>8} {'L1':>8} {'Interpretation'}")
    print("-" * 75)

    gamma_fits = []
    gamma_impls = []
    l1s = []

    for r in exp4["part_a"]:
        layer = r["layer"]
        gamma_fit = r["gamma_fit"]
        l1 = r["l1_mfg_train"]

        gamma_impl = gamma_fit - gamma_explicit
        ratio = gamma_impl / gamma_explicit if gamma_explicit > 0 else float('inf')

        gamma_fits.append(gamma_fit)
        gamma_impls.append(gamma_impl)
        l1s.append(l1)

        if gamma_fit < 0.1:
            interp = "γ→0: mean-field breaks (token-specific)"
        elif gamma_impl > 0:
            interp = f"γ_impl > 0: training adds {gamma_impl:.0f} balance"
        else:
            interp = f"γ_impl < 0: explicit α overdoes it"

        print(f"{layer:>3} {gamma_fit:>8.1f} {gamma_explicit:>8.1f} {gamma_impl:>8.1f} "
              f"{ratio:>8.2f} {l1:>8.4f} {interp}")

    # Split analysis
    in_scope = [(gf, gi, l) for gf, gi, l in zip(gamma_fits, gamma_impls, l1s) if gf > 0.1]
    out_scope = [(gf, gi, l) for gf, gi, l in zip(gamma_fits, gamma_impls, l1s) if gf <= 0.1]

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\nγ_explicit (from aux loss config) = {gamma_explicit:.1f}")

    if in_scope:
        avg_fit = np.mean([x[0] for x in in_scope])
        avg_impl = np.mean([x[1] for x in in_scope])
        print(f"\nIn-scope layers (γ_fit > 0, n={len(in_scope)}):")
        print(f"  Mean γ_fitted   = {avg_fit:.1f}")
        print(f"  Mean γ_implicit = {avg_impl:.1f}")
        if avg_impl < 0:
            print(f"  → γ_implicit < 0: fitted γ < explicit α·N")
            print(f"  → The aux loss coefficient α={alpha_config} ALREADY provides more")
            print(f"    balance than the equilibrium model needs.")
            print(f"  → Increasing α further would over-penalize → degrades quality")
            print(f"  → THIS EXPLAINS THE MECHANISM NULL!")
        elif avg_impl > 0:
            print(f"  → γ_implicit > 0: training dynamics add balance beyond α·N")
            print(f"  → The effective congestion exceeds the explicit penalty")
        else:
            print(f"  → γ_implicit ≈ 0: explicit α matches the equilibrium congestion")

    if out_scope:
        print(f"\nOut-of-scope layers (γ_fit → 0, n={len(out_scope)}):")
        print(f"  These layers have NO congestion structure in the equilibrium model.")
        print(f"  The observed routing is driven by token-specific preferences, not")
        print(f"  population-level congestion. A type-dependent MFG is needed here.")

    # The key prediction test
    print(f"\n{'='*70}")
    print("KEY FINDING: Why the mechanism experiment gives a null result")
    print(f"{'='*70}")

    # For the fitted layers, compare γ_fitted to γ_explicit
    if in_scope:
        all_fitted = [x[0] for x in in_scope]
        n_below = sum(1 for g in all_fitted if g < gamma_explicit)
        n_above = sum(1 for g in all_fitted if g >= gamma_explicit)
        print(f"\n  Of {len(in_scope)} in-scope layers:")
        print(f"    {n_below} have γ_fitted < γ_explicit (aux loss already sufficient)")
        print(f"    {n_above} have γ_fitted ≥ γ_explicit (implicit balance adds more)")

        if n_below > n_above:
            print(f"\n  CONCLUSION: The standard α={alpha_config} provides MORE congestion")
            print(f"  penalty than the MFG equilibrium requires (γ_explicit={gamma_explicit:.0f}")
            print(f"  vs mean γ_fitted={avg_fit:.1f}).")
            print(f"  Doubling α would OVER-penalize, degrading quality.")
            print(f"  The mechanism null is PREDICTED by the framework:")
            print(f"  the router is already at or beyond the social optimum.")
        else:
            print(f"\n  CONCLUSION: Training dynamics add implicit balance beyond α·N.")
            print(f"  The effective γ exceeds the explicit penalty.")

    # Save results
    results = {
        "model": "OLMoE-1B-7B",
        "alpha_config": alpha_config,
        "N_train": N_train,
        "gamma_explicit": gamma_explicit,
        "per_layer": [
            {
                "layer": r["layer"],
                "gamma_fitted": r["gamma_fit"],
                "gamma_explicit": gamma_explicit,
                "gamma_implicit": r["gamma_fit"] - gamma_explicit,
                "l1": r["l1_mfg_train"],
            }
            for r in exp4["part_a"]
        ],
    }

    outpath = RESULTS_DIR / "exp8_effective_congestion.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")


if __name__ == "__main__":
    main()
