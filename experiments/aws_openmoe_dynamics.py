#!/usr/bin/env python3
"""
AWS script: Track MFG dynamics across OpenMoE-8B training checkpoints.

Run on: g5.xlarge (A10G 24GB) or any instance with ≥48GB RAM
Setup:
  pip install torch transformers scipy numpy scikit-learn sentencepiece protobuf colossalai

Usage:
  python aws_openmoe_dynamics.py

Output: openmoe_dynamics.json (download this file)
"""

import json
import time
import sys
import os

import numpy as np
from scipy.special import softmax as scipy_softmax

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Config ──────────────────────────────────────────────────────────────
MODEL_BASE = "OrionZheng/openmoe-8b"
CHECKPOINTS = [
    "OrionZheng/openmoe-8b-200B",
    "OrionZheng/openmoe-8b-400B",
    "OrionZheng/openmoe-8b-600B",
    "OrionZheng/openmoe-8b-800B",
    "OrionZheng/openmoe-8b-1T",
    "OrionZheng/openmoe-8b",  # final (1.1T)
]
TOKENS_B = [200, 400, 600, 800, 1000, 1100]  # billions of tokens

M_EXPECTED = 32  # OpenMoE-8B has 32 experts per MoE layer
K_ROUTE = 2      # top-2 routing

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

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


def fit_gamma(observed_load, q, M, lam=1.0):
    """Fit congestion parameter γ by minimizing L1 residual."""
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best_g, best_l1 = 0.01, np.inf
    # NOTE (paper v2, CHANGELOG): the released results/openmoe_dynamics_v2.json values (13.04, 109.26, 142.51) lie on
    # a 40-point grid, so that file was not produced with this 50-point setting. Same q/mean|q| normalisation as exp11b.
    for g in np.logspace(-2, 2.5, 50):
        # Solve self-consistent equilibrium via iteration
        mu = np.ones(M) / M
        for _ in range(200):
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


def extract_and_analyze(model_name, tokenizer, corpus, device, dtype):
    """Load model, extract routing, compute γ_eff per layer."""
    print(f"  Loading {model_name}...")
    t0 = time.time()

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=device,
            trust_remote_code=True, low_cpu_mem_usage=True,
        )
        model.eval()
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None

    print(f"  Loaded in {time.time()-t0:.0f}s")

    # Find gate/router modules
    gate_modules = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and hasattr(mod, 'weight'):
            if mod.weight.shape[0] == M_EXPECTED:
                if 'gate' in name.lower() or 'router' in name.lower():
                    gate_modules.append((name, mod))

    if not gate_modules:
        # Broader search
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and hasattr(mod, 'weight'):
                if mod.weight.shape[0] <= 64 and ('gate' in name or 'router' in name):
                    gate_modules.append((name, mod))

    print(f"  Found {len(gate_modules)} gate modules")
    if not gate_modules:
        print("  WARNING: No gate modules found. Dumping model structure...")
        for name, mod in model.named_modules():
            if len(name.split('.')) <= 4:
                print(f"    {name}: {type(mod).__name__}")
        del model
        return None

    M_actual = gate_modules[0][1].weight.shape[0]
    n_layers = len(gate_modules)
    print(f"  M={M_actual}, {n_layers} MoE layers")

    # Hook gates
    gate_logits = {i: [] for i in range(n_layers)}
    hooks = []
    for idx, (name, mod) in enumerate(gate_modules):
        def make_hook(layer_idx):
            def fn(module, input, output):
                gate_logits[layer_idx].append(output.detach().cpu().float().numpy())
            return fn
        hooks.append(mod.register_forward_hook(make_hook(idx)))

    # Run corpus
    total_tokens = 0
    for text in corpus:
        inputs = tokenizer(text, return_tensors="pt", max_length=64, truncation=True)
        if device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}
        total_tokens += inputs["input_ids"].shape[1]
        with torch.no_grad():
            model(**inputs)

    for h in hooks:
        h.remove()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc; gc.collect()

    print(f"  Processed {total_tokens} tokens across {len(corpus)} texts")

    # Compute per-layer stats
    layer_stats = []
    for l in range(n_layers):
        arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
        if not arrays:
            continue
        logits = np.concatenate(arrays, axis=0)
        M_l = logits.shape[-1]
        probs = scipy_softmax(logits, axis=-1)
        load = probs.mean(axis=0)
        q = logits.mean(axis=0)

        q_norm = q / (np.abs(q).mean() + 1e-10)
        B0 = float(np.max(q_norm) - np.min(q_norm))
        gc_val = M_l * B0 / max(M_l - 1, 1)

        g_fit, l1 = fit_gamma(load, q, M_l)

        safe = load[load > 1e-15]
        entropy = float(-np.sum(safe * np.log(safe)) / np.log(M_l))
        maxvio = M_l * float(np.max(load)) - 1

        layer_stats.append({
            "gamma_eff": g_fit, "B0": B0, "gamma_c": gc_val,
            "entropy": entropy, "maxvio": maxvio, "l1": l1, "M": M_l,
        })

    valid = [s for s in layer_stats if s is not None]
    if not valid:
        return None

    return {
        "n_tokens": total_tokens,
        "n_layers": n_layers,
        "M": M_actual,
        "avg_gamma_eff": float(np.mean([s["gamma_eff"] for s in valid])),
        "avg_B0": float(np.mean([s["B0"] for s in valid])),
        "avg_gamma_c": float(np.mean([s["gamma_c"] for s in valid])),
        "avg_entropy": float(np.mean([s["entropy"] for s in valid])),
        "avg_maxvio": float(np.mean([s["maxvio"] for s in valid])),
        "layers_above_gc": sum(1 for s in valid if s["gamma_eff"] > s["gamma_c"]),
        "per_layer": layer_stats,
    }


def main():
    print("=" * 70)
    print("OpenMoE-8B Training Dynamics")
    print(f"Device: {DEVICE}, dtype: {DTYPE}")
    print(f"Checkpoints: {len(CHECKPOINTS)}")
    print("=" * 70)

    # Load tokenizer once
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BASE, trust_remote_code=True)

    results = []
    for i, (ckpt, tok_b) in enumerate(zip(CHECKPOINTS, TOKENS_B)):
        print(f"\n--- Checkpoint {i+1}/{len(CHECKPOINTS)}: {ckpt} ({tok_b}B tokens) ---")
        t0 = time.time()

        stats = extract_and_analyze(ckpt, tokenizer, CORPUS, DEVICE, DTYPE)

        if stats is None:
            results.append({"checkpoint": ckpt, "tokens_B": tok_b, "error": "failed"})
            continue

        stats["checkpoint"] = ckpt
        stats["tokens_B"] = tok_b
        results.append(stats)

        elapsed = time.time() - t0
        print(f"  γ_eff={stats['avg_gamma_eff']:.1f}, B₀={stats['avg_B0']:.2f}, "
              f"H={stats['avg_entropy']:.3f}, >γc={stats['layers_above_gc']}/{stats['n_layers']} "
              f"({elapsed:.0f}s)")

    # Summary
    print(f"\n\n{'='*70}")
    print("OPENMOE TRAINING DYNAMICS")
    print(f"{'='*70}")
    print(f"{'Checkpoint':<35} {'Tok':>5} {'γ_eff':>7} {'B₀':>6} {'H':>6} {'>γc':>4}")
    print("-" * 70)
    for r in results:
        if "error" in r:
            print(f"{r['checkpoint']:<35} {r['tokens_B']:>5} FAILED")
        else:
            print(f"{r['checkpoint']:<35} {r['tokens_B']:>5} {r['avg_gamma_eff']:>7.1f} "
                  f"{r['avg_B0']:>6.2f} {r['avg_entropy']:>6.3f} {r['layers_above_gc']:>4}")

    # Save
    outpath = "openmoe_dynamics.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print("Download this file and place in moe/results/")


if __name__ == "__main__":
    main()
