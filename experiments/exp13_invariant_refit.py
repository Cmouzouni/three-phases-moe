"""Exp13, step 2: re-fit the congestion coefficient with shift-invariant estimators.

Reads the per-token gate-logit caches written by exp13_extract_logits.py (same corpus, dtype and
checkpoints as exp11b). Running the published estimator on these caches reproduces the published
exp11b layer averages exactly (checked for every checkpoint; stored as `published_reproduced`).

Why. The published estimator (exp11b `fit_gamma_fast`) fits gamma on q / mean|q|, where q is the
uncentred mean gate logit. Adding a constant to every gate logit leaves routing and the observed
load unchanged but changes mean|q|, hence the fit. The model itself, mu = softmax((q - gamma mu)/lam),
is invariant to such a shift; only the normalisation breaks it.

Estimators (per layer; mu = text-averaged load, q = text-averaged mean gate logit, as in exp11b):
  published   exp11b: q/mean|q|, lam = 1, 40-point grid, solver capped at 150 iterations.
  fp_raw      the paper's model on the raw logits, lam = 1: argmin_gamma ||mu*(gamma) - mu||_1 with
              mu*(gamma) the exact equilibrium (bisection/Newton solver, residual < 1e-14).
              Shift-invariant. Not scale-invariant, as routing is not.
  def_raw     Definition 3.1 (one-step residual) on the raw logits, lam = 1:
              argmin_gamma ||softmax(q - gamma mu) - mu||_1. Shift-invariant.
  fp_centred  fp_raw on (q - mean q)/mean|q - mean q|. Shift- and scale-invariant; reported only
              to show what the normalisation does (routing depends on scale).
  temp        temperature-only softmax: argmin_tau ||softmax(tau q) - mu||_1 (no congestion).
  joint       argmin_{tau, kappa} ||softmax(tau q - kappa mu) - mu||_1 (Definition 3.1 with a free
              temperature; kappa = gamma/lam). Shift-invariant; a common rescaling of q is absorbed
              by tau, so kappa does not move with logit scale.
1-D fits: scan of 41 log-spaced values in [1e-2, 1e3] plus gamma = 0, then golden-section refinement
in log space inside the bracket (no grid quantisation). Values below 1e-2 are reported as 0.

Diagnostics per layer: offset (mean over experts of q), mean|q|, spread (std over experts of q),
mean per-token logit std, Jensen gap ||mean_t softmax(q_t) - softmax(mean_t q_t)||_1, entropy.

Layer averages over 16 layers; bootstrap over texts, B = 200, percentile and basic intervals.

Usage: python -m experiments.exp13_invariant_refit <cache_dir> [--boot 200] [--jobs 7]
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from experiments.exp11b_dynamics_scaled import CHECKPOINTS, M, L, fit_gamma_fast

RESULTS = Path(__file__).parent.parent / "results" / "exp13_invariant_refit.json"
SCAN = np.concatenate([[0.0], np.logspace(-2, 3, 41)])
PHI = (np.sqrt(5) - 1) / 2


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True); e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def equilibrium(q, kappa, tau=1.0):
    """Unique solution of mu = softmax(tau q - kappa mu), kappa >= 0.

    For a normaliser s, mu_i = exp(y_i) with y + kappa e^y = a_i - s (monotone in y). sum_i mu_i(s)
    decreases in s, so s is found by bisection. Newton starts at an upper bound of the root
    (min(b, log(b/kappa)) for b > 0, else b) and converges monotonically.
    """
    a = tau * q
    if kappa <= 0:
        return softmax(a)
    def mus(s):
        b = a - s
        y = np.where(b > 0, np.minimum(b, np.log(np.maximum(b, 1e-300) / kappa)), b)
        for _ in range(100):
            m = np.exp(y); step = (y + kappa * m - b) / (1 + kappa * m); y = y - step
            if np.max(np.abs(step)) < 1e-14: break
        return np.exp(y)
    lo, hi = a.min() - 60.0, a.max() + 6.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mus(mid).sum() > 1: lo = mid
        else: hi = mid
        if hi - lo < 1e-13: break
    mu = mus(0.5 * (lo + hi)); return mu / mu.sum()


def minimise_1d(f, scan=SCAN, iters=30):
    """Scan, then golden-section in log space around the best scan point. Returns (x, f(x))."""
    vals = np.array([f(x) for x in scan]); i = int(np.argmin(vals))
    pos = scan[scan > 0]
    if scan[i] == 0:
        lo, hi = np.log10(pos[0]) - 4, np.log10(pos[0])
    else:
        j = int(np.where(pos == scan[i])[0][0])
        lo = np.log10(pos[max(j - 1, 0)]) - (1 if j == 0 else 0); hi = np.log10(pos[min(j + 1, len(pos) - 1)])
    a, b = lo, hi; c = b - PHI * (b - a); d = a + PHI * (b - a); fc, fd = f(10 ** c), f(10 ** d)
    for _ in range(iters):
        if fc < fd: b, d, fd = d, c, fc; c = b - PHI * (b - a); fc = f(10 ** c)
        else: a, c, fc = c, d, fd; d = a + PHI * (b - a); fd = f(10 ** d)
    x = 10 ** ((a + b) / 2); fx = f(x)
    if fx > vals[i]: x, fx = scan[i], vals[i]
    return (0.0 if x < 1e-2 else float(x)), float(fx)


def fit_fp(load, q):
    return minimise_1d(lambda g: np.abs(equilibrium(q, g) - load).sum())


def fit_def(load, q, tau=1.0):
    return minimise_1d(lambda g: np.abs(softmax(tau * q - g * load) - load).sum())


def fit_temp(load, q):
    return minimise_1d(lambda t: np.abs(softmax(t * q) - load).sum(), scan=np.logspace(-2, 2, 41))


def fit_joint(load, q):
    cache = {}
    def prof(t):
        g, l1 = fit_def(load, q, tau=t); cache[t] = g; return l1
    t, l1 = minimise_1d(prof, scan=np.logspace(-1.5, 1.5, 31))
    if t not in cache: prof(t)
    return float(t), float(cache[t]), float(l1)


def per_text(cache, shift=0.0):
    d = np.load(cache)
    out = {}
    for l in range(L):
        lg = d[f"layer_{l}"].astype(np.float64) + shift
        loads, qs, sds = [], [], []
        for a, b in d["text_boundaries"]:
            x = lg[a:b]; loads.append(softmax(x).mean(0)); qs.append(x.mean(0)); sds.append(x.std(1).mean())
        out[l] = (np.array(loads), np.array(qs), np.array(sds))
    return out, int(d["n_tokens"])


def layer_fits(pt, idx, full=True):
    res = []
    for l in range(L):
        loads, qs, sds = pt[l]
        load = loads[idx].mean(0); q = qs[idx].mean(0)
        r = {}
        r["gamma_fp_raw"], r["l1_fp_raw"] = fit_fp(load, q)
        r["gamma_def_raw"], r["l1_def_raw"] = fit_def(load, q)
        r["tau_joint"], r["kappa_joint"], r["l1_joint"] = fit_joint(load, q)
        if full:
            qc = q - q.mean()
            r.update({"offset": float(q.mean()), "mean_abs_q": float(np.abs(q).mean()),
                      "mean_abs_q_centred": float(np.abs(qc).mean()), "spread": float(q.std()),
                      "token_logit_std": float(sds[idx].mean()),
                      "jensen_gap_l1": float(np.abs(softmax(q) - load).sum()),
                      "entropy": float(-(load * np.log(load)).sum() / np.log(M))})
            r["gamma_published"], r["l1_published"] = map(float, fit_gamma_fast(load, q, M))
            r["gamma_fp_centred"], r["l1_fp_centred"] = fit_fp(load, qc / (np.abs(qc).mean() + 1e-10))
            r["tau_temp"], r["l1_temp"] = fit_temp(load, q)
        res.append(r)
    return res


def run_checkpoint(job):
    ck, cache, B = job
    t0 = time.time(); pt, ntok = per_text(Path(cache) / f"{ck}.npz"); n = len(pt[0][0])
    point = layer_fits(pt, np.arange(n))
    rng = np.random.default_rng(42); keys = ["gamma_fp_raw", "gamma_def_raw", "kappa_joint", "tau_joint"]
    boot = {k: [] for k in keys}
    for _ in range(B):
        f = layer_fits(pt, rng.choice(n, n, replace=True), full=False)
        for k in keys: boot[k].append(float(np.mean([x[k] for x in f])))
    avg = {k: float(np.mean([x[k] for x in point])) for k in point[0]}
    summ = {}
    for k in keys:
        v = avg[k]; bs = np.array(boot[k]); lo, hi = np.percentile(bs, [2.5, 97.5])
        summ[k] = {"point": v, "pct_ci": [float(lo), float(hi)], "basic_ci": [float(2 * v - hi), float(2 * v - lo)],
                   "boot_median": float(np.median(bs)), "samples": [round(x, 5) for x in bs]}
    return ck, {"n_tokens": ntok, "n_texts": n, "layers": point, "avg": avg, "bootstrap": summ, "n_boot": B,
                "seconds": round(time.time() - t0)}


def shift_check(cache, ck, shifts=(0.0, 0.5, 1.0)):
    out = {}
    for s in shifts:
        pt, _ = per_text(Path(cache) / f"{ck}.npz", shift=s)
        f = layer_fits(pt, np.arange(len(pt[0][0])))
        out[str(s)] = {k: float(np.mean([x[k] for x in f])) for k in
                       ["gamma_published", "gamma_fp_raw", "gamma_def_raw", "kappa_joint", "tau_joint", "gamma_fp_centred"]}
    return out


def main():
    args = sys.argv[1:]; cache = args[0]
    B = int(args[args.index("--boot") + 1]) if "--boot" in args else 200
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 7
    only = args[args.index("--only") + 1:] if "--only" in args else CHECKPOINTS
    pub = {r["checkpoint"]: r for r in json.loads((RESULTS.parent / "exp11b_dynamics_scaled.json").read_text())}
    out = {"meta": {"source": "experiments/exp13_invariant_refit.py", "corpus": "exp11b (50 texts, max_length 64, float16 CPU)",
                    "bootstrap": B, "fits": "scan 41 log-spaced in [1e-2,1e3] + 0, golden-section refinement",
                    "aggregation": "text-weighted load and mean logit per layer, one fit per layer, mean over 16 layers"},
           "checkpoints": {}}
    with Pool(jobs) as p:
        for ck, r in p.imap_unordered(run_checkpoint, [(c, cache, B) for c in only]):
            r["published_exp11b"] = pub[ck]["avg_gamma_eff"]
            r["published_reproduced"] = abs(r["avg"]["gamma_published"] - pub[ck]["avg_gamma_eff"]) < 1e-6
            out["checkpoints"][ck] = r
            a = r["avg"]
            print(f"{ck}: pub {a['gamma_published']:.2f} (repro {r['published_reproduced']}) fp_raw {a['gamma_fp_raw']:.3f} "
                  f"def_raw {a['gamma_def_raw']:.3f} joint kappa {a['kappa_joint']:.2f} tau {a['tau_joint']:.2f} "
                  f"centred {a['gamma_fp_centred']:.1f} | {r['seconds']}s", flush=True)
    out["checkpoints"] = {c: out["checkpoints"][c] for c in only}
    if "step25000-tokens104B" in only:
        out["shift_check"] = {"checkpoint": "step25000-tokens104B", "values": shift_check(cache, "step25000-tokens104B")}
        print("shift check", json.dumps(out["shift_check"], indent=1))
    target = RESULTS if only == CHECKPOINTS else RESULTS.with_name("exp13_partial.json")
    target.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
