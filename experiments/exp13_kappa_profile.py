"""Exp13, step 6: is the congestion coefficient identified once a temperature is free?

For every layer-checkpoint (full corpus, no bootstrap), with q the mean gate logit and mu the load:
  one_step_unconstrained  min over tau and kappa in [-20, 20] of ||softmax(tau q - kappa mu) - mu||_1;
                          reports the minimising kappa (negative values allowed).
  eq_joint                min over tau and kappa >= 0 of ||mu*(tau, kappa) - mu||_1 (equilibrium objective);
                          reports kappa and the L1 gain over kappa = 0.
  eq_profile_cost         L1 at kappa = 10 (tau re-optimised) minus L1 at kappa = 0, equilibrium objective.
Usage: python -m experiments.exp13_kappa_profile <cache_dir> [checkpoint ...]   (all 14 by default;
set KP_OUT to write elsewhere, e.g. to run checkpoints in parallel and merge)
"""
import json, os, sys
from pathlib import Path
import numpy as np
from experiments.exp11b_dynamics_scaled import CHECKPOINTS, L
from experiments.exp13_invariant_refit import softmax, equilibrium, per_text

OUT = Path(__file__).parent.parent / "results" / "exp13_kappa_profile.json"
TAUS = np.linspace(0.6, 1.6, 41)


def best_tau(err):
    v = np.array([err(t) for t in TAUS]); i = int(np.argmin(v))
    lo, hi = TAUS[max(i - 1, 0)], TAUS[min(i + 1, len(TAUS) - 1)]
    for _ in range(18):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if err(a) < err(b): hi = b
        else: lo = a
    t = (lo + hi) / 2; return t, err(t)


def main():
    cache = Path(sys.argv[1]); out = {}
    cks = sys.argv[2:] or CHECKPOINTS
    for ck in cks:
        pt, _ = per_text(cache / f"{ck}.npz"); rows = []
        for l in range(L):
            loads, qs, _ = pt[l]; mu = loads.mean(0); q = qs.mean(0)
            os_ = {k: best_tau(lambda t: np.abs(softmax(t * q - k * mu) - mu).sum())[1] for k in np.linspace(-20, 20, 41)}
            k_os = min(os_, key=os_.get)
            eq = {k: best_tau(lambda t: np.abs(equilibrium(q, k, t) - mu).sum())[1] for k in [0, 0.25, 0.5, 1, 2, 5, 10]}
            k_eq = min(eq, key=eq.get)
            rows.append({"layer": l, "kappa_one_step_unconstrained": float(k_os), "l1_one_step_k0": float(os_[0.0]),
                         "l1_one_step_best": float(os_[k_os]), "kappa_eq": float(k_eq), "eq_gain": float(eq[0] - eq[k_eq]),
                         "eq_cost_k10": float(eq[10] - eq[0])})
        out[ck] = rows; print(ck, flush=True)
    allr = [r for v in out.values() for r in v]
    summ = {"n": len(allr), "one_step_kappa_negative": sum(r["kappa_one_step_unconstrained"] < 0 for r in allr),
            "eq_kappa_positive": sum(r["kappa_eq"] > 0 for r in allr), "eq_max_gain": max(r["eq_gain"] for r in allr),
            "eq_cost_k10_range": [min(r["eq_cost_k10"] for r in allr), max(r["eq_cost_k10"] for r in allr)]}
    Path(os.environ.get("KP_OUT", OUT)).write_text(json.dumps({"summary": summ, "checkpoints": out}, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
