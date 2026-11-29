"""Exp13, step 4b: static held-out comparison at convergence from the cached released-model logits.

Same three-way token split and models as exp13_static_check.py (A: quality, B: fitting target,
C: held-out evaluation; consecutive thirds of the tokens), but run on the exp11b corpus logits of the
released model cached by exp13_extract_logits.py (<cache_dir>/main.npz, 673 tokens), because the
119-text exp10 corpus requires re-running the model. Smaller corpus: about 224 tokens per block.

Usage: python -m experiments.exp13_static_main_cache <cache_dir>
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent.parent / "results" / "exp13_static_main_cache.json"


def main():
    from experiments.exp10_definitive import fit_gamma, fit_temperature, M, L
    from experiments.exp13_invariant_refit import softmax, fit_fp, equilibrium
    d = np.load(Path(sys.argv[1]) / "main.npz"); rows = []
    for l in range(L):
        x = d[f"layer_{l}"].astype(np.float64); n = len(x); na = nb = n // 3
        A, B, C = x[:na], x[na:na + nb], x[na + nb:]
        load_b, load_c = softmax(B).mean(0), softmax(C).mean(0); q = A.mean(0)
        l1 = lambda mu: float(np.abs(mu - load_c).sum())
        pub = fit_gamma(load_b, q, M); tmp = fit_temperature(load_b, q); g_raw, _ = fit_fp(load_b, q)
        rows.append({"layer": l, "n_tokens": n, "uniform": l1(np.ones(M) / M), "softmax": l1(softmax(q)),
                     "temp": l1(tmp["mu"]), "mfg_published": l1(pub["mu"]), "gamma_published": float(pub["gamma"]),
                     "mfg_raw": l1(equilibrium(q, g_raw)), "gamma_raw": g_raw, "floor": float(np.abs(load_b - load_c).sum())})
    keys = [k for k in rows[0] if k not in ("layer", "n_tokens")]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    wins = {k: int(sum(r[k] < r["temp"] - 1e-12 for r in rows)) for k in ("mfg_raw", "mfg_published", "softmax")}
    OUT.write_text(json.dumps({"meta": {"source": "experiments/exp13_static_main_cache.py", "corpus": "exp11b (50 texts, 673 tokens), released model", "split": "consecutive token thirds"}, "layers": rows, "mean": mean, "layers_better_than_temp": wins}, indent=1))
    print(json.dumps(mean, indent=1)); print(wins)


if __name__ == "__main__":
    main()
