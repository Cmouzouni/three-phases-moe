#!/usr/bin/env python3
"""
AWS script: Quality estimator robustness for γ_eff trajectory.

Run on: g4dn.2xlarge (T4 16GB, 62GB RAM)
Setup: pip install torch transformers scipy numpy scikit-learn sentencepiece protobuf

Usage: python3 aws_quality_robustness.py
Output: quality_robustness.json (download this file)
"""

import json
import time
import sys
import os
import gc

import numpy as np
from scipy.special import softmax as scipy_softmax
from scipy.stats import trim_mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
M = 64; K = 8; L = 16

CHECKPOINTS = [
    "step5000-tokens20B",
    "step10000-tokens41B",
    "step25000-tokens104B",
    "step35000-tokens146B",
    "step50000-tokens209B",
    "step100000-tokens419B",
    "step200000-tokens838B",
    "step300000-tokens1258B",
    "step400000-tokens1677B",
    "step500000-tokens2097B",
    "step600000-tokens2516B",
    "step750000-tokens3145B",
    "step900000-tokens3774B",
    "step1220000-tokens5117B",
    "main",
]

CORPUS = [
    "The theory of general relativity describes gravity as the curvature of spacetime caused by mass and energy.",
    "DNA replication is a semiconservative process where each strand serves as a template for a new complementary strand.",
    "Transformer architectures revolutionized natural language processing through self-attention mechanisms.",
    "The Silk Road connected East Asia to the Mediterranean facilitating trade in goods and ideas.",
    "Game theory analyzes strategic interactions between rational decision-makers.",
    "Cloud computing has transformed how organizations deploy information technology infrastructure.",
    "The carbon cycle describes movement of carbon through atmosphere oceans and biosphere.",
    "The French Revolution fundamentally altered the political landscape of Europe.",
    "Keynesian economics argues that aggregate demand drives economic output and employment.",
    "Climate change threatens coastal ecosystems through rising sea levels and extreme weather.",
    "The electromagnetic spectrum spans from radio waves through visible light to gamma rays.",
    "Superconductivity occurs when certain materials exhibit zero electrical resistance below a critical temperature.",
    "The human immune system employs innate and adaptive mechanisms to defend against pathogens.",
    "Catalysis accelerates chemical reactions by lowering activation energy barriers.",
    "Chaos theory studies deterministic systems sensitive to initial conditions.",
    "Container orchestration platforms automate deployment and management of applications across clusters.",
    "Graph neural networks extend deep learning to graph-structured data.",
    "Mixture of experts architectures scale model capacity through conditional computation.",
    "The Industrial Revolution transformed society from agrarian economy to machine manufacturing.",
    "The printing press democratized knowledge by making books affordable.",
    "Ancient Egyptian civilization developed hieroglyphic writing and monumental architecture.",
    "The efficient market hypothesis posits that asset prices reflect all available information.",
    "Prospect theory demonstrates that people weight probabilities nonlinearly under uncertainty.",
    "Biodiversity hotspots are regions with exceptional concentrations of endemic species.",
    "The nitrogen cycle involves transformation of nitrogen between atmospheric and terrestrial systems.",
    "The philosophy of science examines foundations and methods of scientific inquiry.",
    "Behavioral economics challenges perfect rationality through research on cognitive biases.",
    "Antibiotics transformed medicine since Fleming's discovery of penicillin.",
    "Neuroscience revealed the brain contains approximately eighty-six billion neurons.",
    "Architecture reflects values of societies from Gothic cathedrals to modernist buildings.",
    "Artificial intelligence progressed from symbolic approaches to deep learning techniques.",
    "Environmental conservation balances economic development with ecological preservation.",
    "Linguistics studies the structure and evolution of human language.",
    "Astronomy has been transformed by space-based telescopes and gravitational wave detectors.",
    "Political philosophy examines questions about justice authority and social organization.",
    "Computing spans from Babbage's engine through transistors to quantum processors.",
    "Thermodynamics governs energy transfer through four fundamental laws.",
    "Evolution by natural selection explains population changes through differential survival.",
    "Plate tectonics drives earthquakes volcanism and mountain building.",
    "Black holes form when massive stars collapse creating inescapable gravitational regions.",
    "CRISPR gene editing allows precise modifications to DNA sequences.",
    "The periodic table organizes elements by atomic number revealing property patterns.",
    "Epigenetics studies heritable changes in gene expression without DNA sequence alterations.",
    "The water cycle circulates water through evaporation condensation precipitation and runoff.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight.",
    "The Renaissance marked a cultural transformation in European art science and philosophy.",
    "Ocean currents redistribute heat from equator to poles influencing regional climates globally.",
    "Coral reefs support twenty-five percent of marine species despite covering less than one percent of ocean floor.",
    "The Enlightenment emphasized reason individualism and skepticism of traditional authority.",
    "Mathematics provides the language for expressing scientific theories with precision.",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16


def fit_gamma(observed_load, q, M_val, lam=1.0):
    """Fit γ by grid search over equilibrium iteration."""
    # NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
    # gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best_g, best_l1 = 0.01, np.inf
    for g in np.logspace(-2, 2.5, 50):
        mu = np.ones(M_val) / M_val
        for _ in range(300):
            logits = (q_norm - g * mu) / lam
            mu_new = scipy_softmax(logits)
            if np.sum(np.abs(mu_new - mu)) < 1e-8:
                break
            mu = 0.3 * mu_new + 0.7 * mu
        l1 = float(np.sum(np.abs(mu - observed_load)))
        if l1 < best_l1:
            best_l1 = l1
            best_g = g
    return best_g, best_l1


def compute_gamma_layer(logits_layer, q_estimator_fn):
    """Compute γ_eff for one layer using a given quality estimator."""
    probs = scipy_softmax(logits_layer, axis=-1)
    load = probs.mean(axis=0)
    q = q_estimator_fn(logits_layer)
    g, l1 = fit_gamma(load, q, M)
    return g


def compute_gamma_layer_split(logits_q, logits_load):
    """Split-half: quality from one set, load from another."""
    probs = scipy_softmax(logits_load, axis=-1)
    load = probs.mean(axis=0)
    q = logits_q.mean(axis=0)
    g, l1 = fit_gamma(load, q, M)
    return g


def main():
    t0 = time.time()
    print("=" * 70)
    print("Quality estimator robustness for γ_eff trajectory")
    print(f"Device: {DEVICE}, dtype: {DTYPE}")
    print(f"Checkpoints: {len(CHECKPOINTS)}, Texts: {len(CORPUS)}")
    print("=" * 70)
    sys.stdout.flush()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load any existing partial results
    results = {}
    if os.path.exists("quality_robustness.json"):
        with open("quality_robustness.json") as f:
            results = json.load(f)
        print(f"  Loaded {len(results)} cached results", flush=True)

    for ci, ckpt in enumerate(CHECKPOINTS):
        if ckpt in results:
            print(f"\n--- [{ci+1}/{len(CHECKPOINTS)}] {ckpt} --- CACHED, skipping", flush=True)
            continue

        print(f"\n--- [{ci+1}/{len(CHECKPOINTS)}] {ckpt} ---", flush=True)
        t_ckpt = time.time()

        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, revision=ckpt if ckpt != "main" else None,
                torch_dtype=DTYPE, device_map=DEVICE,
                trust_remote_code=True, low_cpu_mem_usage=True,
            )
            model.eval()
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            continue

        # Hook gates
        gate_logits = {l: [] for l in range(L)}
        hooks = []
        for name, module in model.named_modules():
            if name.endswith(".mlp.gate"):
                li = int(name.split(".")[2])
                def make_hook(layer_idx):
                    def fn(mod, inp, out):
                        gate_logits[layer_idx].append(out.detach().cpu().float().numpy())
                    return fn
                hooks.append(module.register_forward_hook(make_hook(li)))

        # Run corpus, track text boundaries
        text_boundaries = []
        total_tokens = 0
        for text in CORPUS:
            inputs = tokenizer(text, return_tensors="pt", max_length=64, truncation=True)
            if DEVICE == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}
            n_tok = inputs["input_ids"].shape[1]
            text_boundaries.append((total_tokens, total_tokens + n_tok))
            total_tokens += n_tok
            with torch.no_grad():
                model(**inputs)

        for h in hooks:
            h.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # Build per-layer token arrays
        per_layer = {}
        for l in range(L):
            arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
            per_layer[l] = np.concatenate(arrays, axis=0)  # (T, M)

        # Split-half indices
        half = len(CORPUS) // 2
        split_a = np.concatenate([np.arange(s, e) for s, e in text_boundaries[:half]])
        split_b = np.concatenate([np.arange(s, e) for s, e in text_boundaries[half:]])

        # Compute γ_eff with 4 estimators
        estimators = {
            "mean": lambda x: x.mean(axis=0),
            "median": lambda x: np.median(x, axis=0),
            "trimmed": lambda x: trim_mean(x, proportiontocut=0.1, axis=0),
        }

        ckpt_results = {}
        for est_name, est_fn in estimators.items():
            gammas = [compute_gamma_layer(per_layer[l], est_fn) for l in range(L)]
            ckpt_results[est_name] = float(np.mean(gammas))

        # Split-half
        gammas_split = [compute_gamma_layer_split(per_layer[l][split_a], per_layer[l][split_b]) for l in range(L)]
        ckpt_results["split_half"] = float(np.mean(gammas_split))

        # Reverse split (quality from second half, load from first)
        gammas_rev = [compute_gamma_layer_split(per_layer[l][split_b], per_layer[l][split_a]) for l in range(L)]
        ckpt_results["split_half_rev"] = float(np.mean(gammas_rev))

        results[ckpt] = ckpt_results
        elapsed = time.time() - t_ckpt

        print(f"  {total_tokens} tokens, {elapsed:.0f}s", flush=True)
        print(f"  mean={ckpt_results['mean']:.1f}  median={ckpt_results['median']:.1f}  "
              f"trim={ckpt_results['trimmed']:.1f}  split={ckpt_results['split_half']:.1f}  "
              f"rev={ckpt_results['split_half_rev']:.1f}", flush=True)

        # Save incrementally
        with open("quality_robustness.json", "w") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"  Saved ({len(results)}/{len(CHECKPOINTS)} checkpoints)", flush=True)

    # Summary
    print(f"\n{'='*70}")
    print("TRAJECTORY COMPARISON")
    print(f"{'='*70}")
    print(f"{'Checkpoint':<30s} {'Mean':>7} {'Median':>7} {'Trim':>7} {'Split':>7} {'RevSp':>7}")
    print("-" * 68)

    for ckpt in CHECKPOINTS:
        if ckpt not in results:
            continue
        r = results[ckpt]
        print(f"{ckpt:<30s} {r['mean']:>7.1f} {r['median']:>7.1f} "
              f"{r['trimmed']:>7.1f} {r['split_half']:>7.1f} {r['split_half_rev']:>7.1f}")

    # Correlations
    ckpts_ok = [c for c in CHECKPOINTS if c in results]
    mean_vals = [results[c]["mean"] for c in ckpts_ok]
    for est in ["median", "trimmed", "split_half", "split_half_rev"]:
        alt_vals = [results[c][est] for c in ckpts_ok]
        corr = np.corrcoef(mean_vals, alt_vals)[0, 1]
        print(f"  Correlation(mean, {est}): r = {corr:.3f}")

    # Save
    with open("quality_robustness.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved quality_robustness.json")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
