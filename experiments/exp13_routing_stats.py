"""Exp13, step 5: shift-invariant routing statistics across the 14 OLMoE checkpoints.

Reads the gate-logit caches of exp13_extract_logits.py. Per checkpoint, per layer, then averaged over
the 16 layers, with 95% percentile intervals from B = 1000 bootstrap resamples of the 50 texts:
  H_P        normalised entropy of the mean router probability P_i (the load used by the fits).
  H_f        normalised entropy of the top-8 dispatch fractions f_i (what the auxiliary loss sees).
  maxvio_f   M * max_i f_i - 1 (dispatch max-violation; 0 = perfectly balanced).
  cv_f       coefficient of variation of f_i across experts.
  spread     std across experts of the mean gate logit (shift-invariant).
  token_std  mean over tokens of the std across experts of the token's gate logits (shift-invariant).
  offset     mean gate logit (not shift-invariant; routing ignores it). Reported because the
             published estimator depends on it through mean|q|.
  mean_abs_q mean_i |mean gate logit_i|, the published estimator's normaliser.
Also: per-layer Pearson correlations, across all 16 x 14 layer-checkpoints, of log(published gamma)
with log(1/mean|q|), log(1/spread) and log(1/token_std), using exp13_invariant_refit.json.

Usage: python -m experiments.exp13_routing_stats <cache_dir>
"""
import json, sys
from pathlib import Path
import numpy as np
from experiments.exp11b_dynamics_scaled import CHECKPOINTS, M, L

RES = Path(__file__).parent.parent / "results"
K = 8


def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)


def per_text(f):
    d = np.load(f); out = []
    for l in range(L):
        lg = d[f"layer_{l}"].astype(np.float64); rows = []
        for a, b in d["text_boundaries"]:
            x = lg[a:b]; top = np.argsort(-x, axis=1)[:, :K]
            cnt = np.zeros(M); np.add.at(cnt, top.ravel(), 1)
            rows.append({"P": softmax(x).mean(0), "cnt": cnt, "n": b - a, "q": x.mean(0), "tstd": x.std(1).mean()})
        out.append(rows)
    return out


def stats(pt, idx):
    per_layer = []
    for rows in pt:
        P = np.mean([rows[i]["P"] for i in idx], 0)
        cnt = np.sum([rows[i]["cnt"] for i in idx], 0); f = cnt / cnt.sum()
        q = np.mean([rows[i]["q"] for i in idx], 0)
        H = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(M))
        per_layer.append({"H_P": H(P), "H_f": H(f), "maxvio_f": float(M * f.max() - 1), "cv_f": float(f.std() / f.mean()),
                          "spread": float(q.std()), "token_std": float(np.mean([rows[i]["tstd"] for i in idx])),
                          "offset": float(q.mean()), "mean_abs_q": float(np.abs(q).mean())})
    return per_layer


def main():
    cache = Path(sys.argv[1]); B = 1000; out = {"meta": {"bootstrap": B, "top_k": K, "source": "experiments/exp13_routing_stats.py"},
                                               "checkpoints": {}}
    for ck in CHECKPOINTS:
        pt = per_text(cache / f"{ck}.npz"); n = len(pt[0]); point = stats(pt, np.arange(n))
        keys = list(point[0]); avg = {k: float(np.mean([x[k] for x in point])) for k in keys}
        rng = np.random.default_rng(7); boots = {k: [] for k in keys}
        for _ in range(B):
            s = stats(pt, rng.choice(n, n, replace=True))
            for k in keys: boots[k].append(np.mean([x[k] for x in s]))
        ci = {k: [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))] for k in keys}
        out["checkpoints"][ck] = {"avg": avg, "ci": ci, "layers": point}
        print(ck, {k: round(v, 4) for k, v in avg.items()}, flush=True)
    refit = json.loads((RES / "exp13_invariant_refit.json").read_text())["checkpoints"]
    g, a, s, t = [], [], [], []
    for ck in CHECKPOINTS:
        for l in range(L):
            lay = refit[ck]["layers"][l]
            g.append(np.log(lay["gamma_published"])); a.append(np.log(1 / lay["mean_abs_q"]))
            s.append(np.log(1 / out["checkpoints"][ck]["layers"][l]["spread"])); t.append(np.log(1 / out["checkpoints"][ck]["layers"][l]["token_std"]))
    g = np.array(g); cor = lambda x: float(np.corrcoef(g, np.array(x))[0, 1])
    floor = float(np.mean(np.isclose(np.exp(g), 0.01)))
    unfl = ~np.isclose(np.exp(g), 0.01)
    corf = lambda x: float(np.corrcoef(g[unfl], np.array(x)[unfl])[0, 1])
    out["published_gamma_correlations"] = {
        "n_layer_checkpoints": int(len(g)), "share_at_grid_floor": floor,
        "all": {"log_inv_mean_abs_q": cor(a), "log_inv_spread": cor(s), "log_inv_token_std": cor(t)},
        "off_floor": {"n": int(unfl.sum()), "log_inv_mean_abs_q": corf(a), "log_inv_spread": corf(s), "log_inv_token_std": corf(t)}}
    print(json.dumps(out["published_gamma_correlations"], indent=1))
    (RES / "exp13_routing_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
