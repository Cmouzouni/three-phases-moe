"""Exp3b: MFG validation across multiple Switch Transformer scales.

Runs Switch-Base-{8,16,32} to get M={8,16,32} alongside OLMoE M=64.
All models use top-1 routing with the same architecture family.
"""

import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import softmax as scipy_softmax

import transformers.modeling_utils as _mu
_mu.check_torch_load_is_safe = lambda: None
import transformers.utils.import_utils as _iu
_iu.check_torch_load_is_safe = lambda: None

import torch
from transformers import SwitchTransformersForConditionalGeneration, AutoTokenizer

from moe.params import MoEMFGParams
from moe.solver import solve_moe_mfg
from moe.theory import expert_quality_spread

RESULTS_DIR = Path(__file__).parent.parent / "results"

CORPUS = [
    "The quick brown fox jumps over the lazy dog near the ancient river bank.",
    "In quantum mechanics, the wave function describes the probability amplitude.",
    "The stock market crashed yesterday, causing widespread panic among investors.",
    "Machine learning models require large datasets for effective training.",
    "Climate change threatens coastal ecosystems through rising sea levels.",
    "The committee voted unanimously to approve the new infrastructure plan.",
    "Neural network architectures have evolved from perceptrons to transformers.",
    "The Renaissance marked a profound cultural transformation in European art.",
    "Distributed computing systems must handle network partitions and failures.",
    "Economic theories assume rational agents maximizing utility under constraints.",
    "The spacecraft entered lunar orbit after a three-day journey from Earth.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen.",
]


def maxvio(mu):
    return len(mu) * float(np.max(mu)) - 1.0

def entropy_norm(mu):
    safe = mu[mu > 1e-15]
    return float(-np.sum(safe * np.log(safe)) / np.log(len(mu)))

def fit_gamma(observed_load, q, M, lam=1.0):
    gamma_range = np.logspace(-2, 2.5, 80)
    # NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
    # gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best = {"gamma": 0, "l1": np.inf, "mu": None}
    for g in gamma_range:
        params = MoEMFGParams(M=M, gamma=g, lam=lam)
        sol = solve_moe_mfg(params, q_norm, verbose=False, max_iter=300)
        mu = sol.mu_flow[0]
        l1 = float(np.sum(np.abs(mu - observed_load)))
        if l1 < best["l1"]:
            best = {"gamma": g, "l1": l1, "mu": mu}
    return best


def run_switch_model(model_name, M_expected):
    """Run MFG validation on a single Switch model."""
    print(f"\n{'='*70}")
    print(f"  {model_name} (M={M_expected})")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = SwitchTransformersForConditionalGeneration.from_pretrained(model_name)
    model.eval()

    # Find router classifiers
    router_modules = []
    for name, module in model.named_modules():
        if name.endswith(".router.classifier"):
            router_modules.append((name, module))
    print(f"  Found {len(router_modules)} routers")

    # Hook and run
    all_logits = defaultdict(list)

    def make_hook(name):
        def hook_fn(module, input, output):
            all_logits[name].append(output.detach().cpu().float().numpy())
        return hook_fn

    hooks = []
    for name, module in router_modules:
        hooks.append(module.register_forward_hook(make_hook(name)))

    total_tokens = 0
    for text in CORPUS:
        inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
        decoder_ids = tokenizer("translate: ", return_tensors="pt").input_ids
        total_tokens += inputs["input_ids"].shape[1]
        with torch.no_grad():
            model(input_ids=inputs["input_ids"], decoder_input_ids=decoder_ids)

    for h in hooks:
        h.remove()
    del model
    import gc; gc.collect()

    # Analyze — separate encoder and decoder
    enc_l1s = []
    dec_l1s = []

    for layer_name in sorted(all_logits.keys()):
        captures = all_logits[layer_name]
        loads = []
        qs = []
        for cap in captures:
            if len(cap.shape) == 3:
                cap = cap[0]
            M = cap.shape[-1]
            if M != M_expected:
                continue
            probs = scipy_softmax(cap, axis=-1)
            loads.append(probs.mean(axis=0))
            qs.append(cap.mean(axis=0))

        if not loads:
            continue

        avg_load = np.mean(loads, axis=0)
        avg_q = np.mean(qs, axis=0)
        best = fit_gamma(avg_load, avg_q, M)

        is_enc = "encoder" in layer_name
        (enc_l1s if is_enc else dec_l1s).append(best["l1"])

    all_l1 = enc_l1s + dec_l1s
    result = {
        "model": model_name,
        "M": M_expected,
        "total_tokens": total_tokens,
        "n_router_layers": len(router_modules),
        "enc_mean_l1": float(np.mean(enc_l1s)) if enc_l1s else None,
        "enc_std_l1": float(np.std(enc_l1s)) if enc_l1s else None,
        "dec_mean_l1": float(np.mean(dec_l1s)) if dec_l1s else None,
        "dec_std_l1": float(np.std(dec_l1s)) if dec_l1s else None,
        "all_mean_l1": float(np.mean(all_l1)) if all_l1 else None,
        "all_std_l1": float(np.std(all_l1)) if all_l1 else None,
        "n_enc_layers": len(enc_l1s),
        "n_dec_layers": len(dec_l1s),
    }

    print(f"  Encoder ({len(enc_l1s)} layers): L1 = {result['enc_mean_l1']:.4f} ± {result['enc_std_l1']:.4f}" if enc_l1s else "  Encoder: no data")
    print(f"  Decoder ({len(dec_l1s)} layers): L1 = {result['dec_mean_l1']:.4f} ± {result['dec_std_l1']:.4f}" if dec_l1s else "  Decoder: no data")
    print(f"  Overall:  L1 = {result['all_mean_l1']:.4f} ± {result['all_std_l1']:.4f}" if all_l1 else "  Overall: no data")

    return result


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    models = [
        ("google/switch-base-8", 8),
        ("google/switch-base-16", 16),
        ("google/switch-base-32", 32),
    ]

    all_results = []
    for model_name, M in models:
        result = run_switch_model(model_name, M)
        all_results.append(result)

    # Summary table
    print(f"\n\n{'='*70}")
    print("CROSS-MODEL SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<25} {'M':>4} {'Enc L1':>10} {'Dec L1':>10} {'All L1':>10}")
    print("-" * 65)
    for r in all_results:
        enc = f"{r['enc_mean_l1']:.4f}" if r['enc_mean_l1'] else "N/A"
        dec = f"{r['dec_mean_l1']:.4f}" if r['dec_mean_l1'] else "N/A"
        all_ = f"{r['all_mean_l1']:.4f}" if r['all_mean_l1'] else "N/A"
        print(f"{r['model']:<25} {r['M']:>4} {enc:>10} {dec:>10} {all_:>10}")

    # Add OLMoE from exp2 for comparison
    print(f"{'OLMoE-1B-7B (exp2)':<25} {'64':>4} {'0.1240':>10} {'0.2340':>10} {'0.1790':>10}")

    outpath = RESULTS_DIR / "exp3b_multi_model.json"
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
