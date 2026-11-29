"""Exp13: numerical check of Proposition 2.3 (congestion acts as temperature lambda + gamma/M).

For M = 64, lambda = 1, q ~ -0.8 + s N(0, I) with spread s in {0.4, 0.8} (OLMoE mean-logit spreads are
0.34-0.79), and gamma in {2, 5, 10, 20, 40, 60}, 200 instances each (seed 0): L1 distance between the
equilibrium mu*(gamma) and softmax(q / (lambda + gamma/M)). Reports median and 90th percentile, and the
median max_i M mu*_i (how far the load is from uniform).
Usage: python -m experiments.exp13_prop23_check
"""
import json
from pathlib import Path
import numpy as np
from experiments.exp13_invariant_refit import softmax, equilibrium

OUT = Path(__file__).parent.parent / "results" / "exp13_prop23_check.json"
M = 64


def main():
    rng = np.random.default_rng(0); res = {}
    for s in (0.4, 0.8):
        res[str(s)] = {}
        for g in (2, 5, 10, 20, 40, 60):
            d, mx = [], []
            for _ in range(200):
                q = -0.8 + s * rng.normal(size=M); mu = equilibrium(q, g)
                d.append(np.abs(mu - softmax(q / (1 + g / M))).sum()); mx.append(M * mu.max())
            res[str(s)][str(g)] = {"median_l1": float(np.median(d)), "p90_l1": float(np.percentile(d, 90)),
                                   "median_max_load_ratio": float(np.median(mx))}
    OUT.write_text(json.dumps(res, indent=1))
    for s, v in res.items():
        print("spread", s, {g: (round(x["median_l1"], 4), round(x["median_max_load_ratio"], 2)) for g, x in v.items()})


if __name__ == "__main__":
    main()
