"""Exp13, step 4: static held-out comparison (exp10 protocol) with shift-invariant fits.

Re-runs the released OLMoE-1B-7B on the exp10 corpus (119 texts, max_length 128, float16 CPU), same
three-way token split (A: quality, B: fitting target, C: held-out evaluation), and reports held-out
L1 on C for:
  uniform           1/M.
  softmax           softmax(q_A): no fitted parameter.
  temp              softmax(q_A / T), T fitted on B (exp10 baseline; scale- and shift-free).
  mfg_published     exp10 `fit_gamma`: q_A / mean|q_A|, lambda = 1, gamma on a 60-point grid.
  mfg_raw           mu = softmax(q_A - gamma mu), lambda = 1, gamma fitted on B (exp13 fp_raw).
  floor             ||load_B - load_C||_1.
The per-token logits are cached to <cache_dir>/main_exp10corpus.npz.

Usage: python -m experiments.exp13_static_check <cache_dir>
"""
import gc, json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent.parent / "results" / "exp13_static_check.json"


def extract(cache_file):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.exp10_definitive import CORPUS, MODEL_NAME, L
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
    model.eval(); caps = {l: [] for l in range(L)}; hooks = []
    for name, module in model.named_modules():
        if name.endswith(".mlp.gate"):
            li = int(name.split(".")[2])
            def make(li):
                def fn(mod, inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    caps[li].append(t.detach().cpu().float().numpy().reshape(-1, t.shape[-1]))
                return fn
            hooks.append(module.register_forward_hook(make(li)))
    for text in CORPUS:
        ids = tok(text, return_tensors="pt", max_length=128, truncation=True)["input_ids"]
        with torch.no_grad(): model(input_ids=ids)
    for h in hooks: h.remove()
    np.savez_compressed(cache_file, **{f"layer_{l}": np.concatenate(caps[l]).astype(np.float32) for l in range(L)})
    del model; gc.collect()


def main():
    from experiments.exp10_definitive import fit_gamma, fit_temperature, M, L
    from experiments.exp13_invariant_refit import softmax, fit_fp, equilibrium
    cache = Path(sys.argv[1]) / "main_exp10corpus.npz"
    if not cache.exists(): extract(cache)
    d = np.load(cache); rows = []
    for l in range(L):
        x = d[f"layer_{l}"].astype(np.float64); n = len(x); na = nb = n // 3
        A, B, C = x[:na], x[na:na + nb], x[na + nb:]
        load_b, load_c = softmax(B).mean(0), softmax(C).mean(0); q = A.mean(0)
        l1 = lambda mu: float(np.abs(mu - load_c).sum())
        pub = fit_gamma(load_b, q, M); tmp = fit_temperature(load_b, q); g_raw, _ = fit_fp(load_b, q)
        rows.append({"layer": l, "n_tokens": n, "uniform": l1(np.ones(M) / M), "softmax": l1(softmax(q)),
                     "temp": l1(tmp["mu"]), "mfg_published": l1(pub["mu"]), "gamma_published": float(pub["gamma"]),
                     "mfg_raw": l1(equilibrium(q, g_raw)), "gamma_raw": g_raw, "floor": float(np.abs(load_b - load_c).sum())})
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("layer", "n_tokens")}
    OUT.write_text(json.dumps({"layers": rows, "mean": mean}, indent=1))
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
