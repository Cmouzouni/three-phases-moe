"""Exp13: non-unimodality of the one-step residual R(gamma) (Theorem 3.2(iii)).

Checks the explicit counterexample and counts, among random instances (M uniform in {3..8}, q ~ N(0,1),
mu ~ Dirichlet(1), lambda = 1, seed 0), those whose R has more than one local minimum on a fine grid of [0, 30].
Usage: python -m experiments.exp13_unimodality [n_instances]
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent.parent / "results" / "exp13_unimodality.json"
G = np.linspace(0, 30, 3001)


def R(q, mu, g):
    x = q - g * mu; e = np.exp(x - x.max()); return np.abs(e / e.sum() - mu).sum()


def n_local_min(q, mu):
    r = np.array([R(q, mu, g) for g in G]); d = np.diff(r)
    interior = int(np.sum((d[:-1] < -1e-12) & (d[1:] > 1e-12)))
    return interior + int(d[0] > 1e-12)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    q = np.array([-0.95, 0.35, 0.75]); mu = np.array([0.212, 0.423, 0.366]); mu = mu / mu.sum()
    ex = {"R(0)": R(q, mu, 0), "R(1.5)": R(q, mu, 1.5), "R(5)": R(q, mu, 5), "local_minima": n_local_min(q, mu)}
    rng = np.random.default_rng(0); multi = 0
    for _ in range(n):
        M = int(rng.integers(3, 9)); qq = rng.normal(size=M); mm = rng.dirichlet(np.ones(M))
        multi += n_local_min(qq, mm) > 1
    res = {"counterexample": ex, "n_instances": n, "multiple_local_minima": multi}
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
