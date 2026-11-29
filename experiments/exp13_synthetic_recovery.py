"""Exp13, step 3: synthetic recovery and invariance checks for the gamma estimators.

The first version's recovery table (results/synthetic_recovery.json) has no generating script in this
repository. This script regenerates the test and releases the generator.

Generator. For true gamma in {5, 10, 15, 20, 30, 40} and 6 random quality vectors per noise level:
q ~ N(0, s^2 I_64) with logit scale s (default 0.8, the typical spread of OLMoE mean gate logits) plus
an offset c (default -0.8, the typical mean gate logit); the observed load is the exact equilibrium
mu = softmax(q - gamma mu) (lambda = 1). The estimator sees the load and q + eps, eps ~ N(0, sigma_q^2).

Estimators: `published` (exp11b `fit_gamma_fast`, q / mean|q|, 40-point grid), `fp_raw` and `def_raw`
(exp13_invariant_refit). Checks:
  recovery    median / mean / max relative error per noise level sigma_q in {0, 0.1, 0.3}.
  shift       same equilibrium, q shifted by c in {0, +0.5, +1}: the true gamma is unchanged.
  scale       logits multiplied by s' in {0.5, 1, 2} with gamma fixed: the true gamma is unchanged.
  no_game     no congestion at all (gamma = 0): heterogeneous tokens x_t ~ N(q, 0.5^2 I) routed by plain
              softmax; load = mean_t softmax(x_t), q = mean_t x_t. Reports the gamma each estimator
              attributes to token heterogeneity alone.

Usage: python -m experiments.exp13_synthetic_recovery
"""
import json
from pathlib import Path
import numpy as np
from experiments.exp11b_dynamics_scaled import fit_gamma_fast
from experiments.exp13_invariant_refit import equilibrium, fit_fp, fit_def, softmax

OUT = Path(__file__).parent.parent / "results" / "exp13_synthetic_recovery.json"
M = 64
GAMMAS = [5, 10, 15, 20, 30, 40]


def estimators(load, q):
    return {"published": float(fit_gamma_fast(load, q, M)[0]), "fp_raw": fit_fp(load, q)[0], "def_raw": fit_def(load, q)[0]}


def errors(rows):
    out = {}
    for k in ["published", "fp_raw", "def_raw"]:
        e = np.array([abs(r["fits"][k] - r["true"]) / r["true"] for r in rows])
        out[k] = {"median": float(np.median(e)), "mean": float(e.mean()), "max": float(e.max())}
    return out


def main(scale=0.8, offset=-0.8, n_per=6):
    rng = np.random.default_rng(2026)
    res = {"meta": {"M": M, "scale": scale, "offset": offset, "gammas": GAMMAS, "n_per_gamma": n_per}}
    rec = {}
    for sigma in [0.0, 0.1, 0.3]:
        rows = []
        for g in GAMMAS:
            for _ in range(n_per):
                q = offset + scale * rng.normal(size=M); mu = equilibrium(q, g)
                rows.append({"true": g, "fits": estimators(mu, q + sigma * rng.normal(size=M))})
        rec[str(sigma)] = {"errors": errors(rows), "rows": rows}
    res["recovery"] = rec
    q0 = offset + scale * rng.normal(size=M)
    res["shift"] = {}
    res["scale"] = {}
    for g in [10, 30]:
        mu = equilibrium(q0, g)
        res["shift"][str(g)] = {str(c): estimators(mu, q0 + c) for c in [0.0, 0.5, 1.0]}
        res["scale"][str(g)] = {}
        for s in [0.5, 1.0, 2.0]:
            q = s * q0; res["scale"][str(g)][str(s)] = estimators(equilibrium(q, g), q)
    res["no_game"] = {}
    for s in [0.5, 1.0, 2.0]:
        fits = []
        for _ in range(n_per):
            qbar = offset + s * scale * rng.normal(size=M)
            x = qbar + 0.5 * s * rng.normal(size=(700, M))
            fits.append(estimators(softmax(x).mean(0), x.mean(0)))
        res["no_game"][str(s)] = {k: float(np.median([f[k] for f in fits])) for k in fits[0]}
    OUT.write_text(json.dumps(res, indent=1))
    for sigma, r in rec.items():
        print("sigma", sigma, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r["errors"].items()})
    print("shift", json.dumps(res["shift"])); print("scale", json.dumps(res["scale"])); print("no_game", json.dumps(res["no_game"]))


if __name__ == "__main__":
    main()
