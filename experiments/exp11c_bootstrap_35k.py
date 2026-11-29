"""Exp11c: Bootstrap CIs at step 35K (the surge peak).

Downloads OLMoE step35000-tokens146B, runs 50 texts, computes
50 bootstrap resamples for γ_eff confidence interval.

Output: exp11c_bootstrap_35k.json
"""

import json
import time
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax as scipy_softmax

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RESULTS_DIR = Path(__file__).parent.parent / "results"
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
REVISION = "step35000-tokens146B"
M = 64; K = 8; L = 16
N_BOOTSTRAP = 50

# NOTE (paper v2, CHANGELOG §5): the comment below is wrong; 7 of the 50 texts differ from exp11b.
# Same 50-text corpus as exp11b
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


def fit_gamma(observed_load, q, M_val, lam=1.0):
    """Fit congestion parameter γ by minimizing L1 residual."""
    # NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
    # gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best_g, best_l1 = 0.01, np.inf
    for g in np.logspace(-2, 2.5, 60):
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


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    print("=" * 70)
    print(f"Bootstrap CIs at step 35K ({REVISION})")
    print(f"Corpus: {len(CORPUS)} texts, {N_BOOTSTRAP} bootstrap resamples")
    print("=" * 70)
    sys.stdout.flush()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Loading model...")
    sys.stdout.flush()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, revision=REVISION,
        torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model loaded in {time.time()-t0:.0f}s")
    sys.stdout.flush()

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

    # Run corpus — track per-text boundaries for bootstrap
    text_boundaries = []  # (start, end) token indices
    total_tokens = 0
    for i, text in enumerate(CORPUS):
        inputs = tokenizer(text, return_tensors="pt", max_length=64, truncation=True)
        n_tok = inputs["input_ids"].shape[1]
        text_boundaries.append((total_tokens, total_tokens + n_tok))
        total_tokens += n_tok
        with torch.no_grad():
            model(input_ids=inputs["input_ids"])
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(CORPUS)} texts, {total_tokens} tokens", flush=True)

    for h in hooks:
        h.remove()
    del model
    import gc; gc.collect()
    print(f"Total tokens: {total_tokens}")
    sys.stdout.flush()

    # Build per-token arrays
    per_token = {}
    for l in range(L):
        arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
        per_token[l] = np.concatenate(arrays, axis=0)

    # Full-sample γ_eff
    def compute_gamma_eff(token_indices):
        """Compute average γ_eff for given token indices."""
        gammas = []
        for l in range(L):
            logits = per_token[l][token_indices]
            probs = scipy_softmax(logits, axis=-1)
            load = probs.mean(axis=0)
            q = logits.mean(axis=0)
            g, _ = fit_gamma(load, q, M)
            gammas.append(g)
        return np.mean(gammas)

    all_indices = np.arange(total_tokens)
    gamma_full = compute_gamma_eff(all_indices)
    print(f"\nFull-sample γ_eff = {gamma_full:.1f}")
    sys.stdout.flush()

    # Bootstrap: resample TEXTS (not tokens) to preserve within-text structure
    rng = np.random.RandomState(42)
    n_texts = len(CORPUS)
    bootstrap_gammas = []

    for b in range(N_BOOTSTRAP):
        # Sample texts with replacement
        text_idx = rng.choice(n_texts, size=n_texts, replace=True)
        token_indices = np.concatenate([
            np.arange(text_boundaries[t][0], text_boundaries[t][1])
            for t in text_idx
        ])
        g = compute_gamma_eff(token_indices)
        bootstrap_gammas.append(g)
        if (b + 1) % 10 == 0:
            print(f"  Bootstrap {b+1}/{N_BOOTSTRAP}: γ_eff = {g:.1f}", flush=True)

    # CIs
    ci_lo = float(np.percentile(bootstrap_gammas, 2.5))
    ci_hi = float(np.percentile(bootstrap_gammas, 97.5))

    print(f"\n{'='*70}")
    print(f"Step 35K: γ_eff = {gamma_full:.1f} [{ci_lo:.1f}, {ci_hi:.1f}]")
    print(f"{'='*70}")

    # Also compute B0, entropy, etc.
    b0_vals = []
    entropy_vals = []
    for l in range(L):
        logits = per_token[l]
        probs = scipy_softmax(logits, axis=-1)
        load = probs.mean(axis=0)
        q = logits.mean(axis=0)
        q_norm = q / (np.abs(q).mean() + 1e-10)
        b0 = float(np.max(q_norm) - np.min(q_norm))
        b0_vals.append(b0)
        safe = load[load > 1e-15]
        entropy_vals.append(float(-np.sum(safe * np.log(safe)) / np.log(M)))

    result = {
        "checkpoint": REVISION,
        "n_tokens": total_tokens,
        "n_texts": len(CORPUS),
        "n_bootstrap": N_BOOTSTRAP,
        "avg_gamma_eff": gamma_full,
        "gamma_eff_ci": [ci_lo, ci_hi],
        "avg_B0": float(np.mean(b0_vals)),
        "avg_entropy": float(np.mean(entropy_vals)),
        "bootstrap_gammas": [float(g) for g in bootstrap_gammas],
    }

    outpath = RESULTS_DIR / "exp11c_bootstrap_35k.json"
    with open(outpath, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
