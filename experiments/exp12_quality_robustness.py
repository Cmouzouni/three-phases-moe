"""Exp12: Robustness of γ_eff to alternative quality estimators.

Addresses reviewer concern: does the three-phase trajectory survive
if quality is estimated differently?

Phase 1: Extract per-token gate logits for all checkpoints (slow, model I/O)
Phase 2: Compute γ_eff with 4 quality estimators from saved logits (fast)

Quality estimators:
  (a) Mean gate logit (paper's default)
  (b) Median gate logit
  (c) Trimmed mean (10% each tail)
  (d) Split-half: first 25 texts for quality, last 25 for load

If all 4 trajectories show the same inverted-U, the circularity objection
is addressed: the finding is not an artifact of the quality estimation method.
"""

import json
import time
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax as scipy_softmax
from scipy.stats import trim_mean

RESULTS_DIR = Path(__file__).parent.parent / "results"
CACHE_DIR = RESULTS_DIR / "logit_cache"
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


# ══════════════════════════════════════════════════════════════════════
# PHASE 1: Extract and cache per-token logits
# ══════════════════════════════════════════════════════════════════════

def phase1_extract():
    """Load each checkpoint, extract per-token logits, save to disk."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for i, ckpt in enumerate(CHECKPOINTS):
        cache_file = CACHE_DIR / f"{ckpt}.npz"
        if cache_file.exists():
            print(f"  [{i+1}/{len(CHECKPOINTS)}] {ckpt}: cached, skipping", flush=True)
            continue

        print(f"  [{i+1}/{len(CHECKPOINTS)}] {ckpt}: loading...", flush=True)
        t0 = time.time()

        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, revision=ckpt if ckpt != "main" else None,
                torch_dtype=torch.float16, device_map="cpu",
                trust_remote_code=True, low_cpu_mem_usage=True,
            )
            model.eval()
        except Exception as e:
            print(f"    FAILED: {e}", flush=True)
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
            n_tok = inputs["input_ids"].shape[1]
            text_boundaries.append((total_tokens, total_tokens + n_tok))
            total_tokens += n_tok
            with torch.no_grad():
                model(input_ids=inputs["input_ids"])

        for h in hooks:
            h.remove()
        del model
        import gc; gc.collect()

        # Concatenate per-layer logits
        save_dict = {"text_boundaries": np.array(text_boundaries), "n_tokens": total_tokens}
        for l in range(L):
            arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
            save_dict[f"layer_{l}"] = np.concatenate(arrays, axis=0)  # (T, M)

        np.savez_compressed(cache_file, **save_dict)
        print(f"    {total_tokens} tokens, saved in {time.time()-t0:.0f}s", flush=True)


# ══════════════════════════════════════════════════════════════════════
# PHASE 2: Compute γ_eff with 4 quality estimators
# ══════════════════════════════════════════════════════════════════════

def compute_quality_mean(logits):
    """Default: mean gate logit per expert."""
    return logits.mean(axis=0)

def compute_quality_median(logits):
    """Alternative: median gate logit per expert."""
    return np.median(logits, axis=0)

def compute_quality_trimmed(logits):
    """Alternative: 10%-trimmed mean (robust to outlier tokens)."""
    return trim_mean(logits, proportiontocut=0.1, axis=0)

def compute_gamma_eff(logits, q_estimator, M_val=64):
    """Compute layer-averaged γ_eff using a given quality estimator."""
    probs = scipy_softmax(logits, axis=-1)
    load = probs.mean(axis=0)
    q = q_estimator(logits)
    g, l1 = fit_gamma(load, q, M_val)
    return g

def compute_gamma_eff_split(logits_q, logits_load, M_val=64):
    """Split-half: quality from one set, load from another."""
    probs = scipy_softmax(logits_load, axis=-1)
    load = probs.mean(axis=0)
    q = logits_q.mean(axis=0)
    g, l1 = fit_gamma(load, q, M_val)
    return g


def phase2_analyze():
    """Compute γ_eff with 4 estimators from cached logits."""
    results = {}

    for ckpt in CHECKPOINTS:
        cache_file = CACHE_DIR / f"{ckpt}.npz"
        if not cache_file.exists():
            print(f"  {ckpt}: no cache, skipping", flush=True)
            continue

        data = np.load(cache_file)
        text_bounds = data["text_boundaries"]
        n_texts = len(text_bounds)
        half = n_texts // 2

        # Token indices for split-half
        split_a_tokens = np.concatenate([np.arange(s, e) for s, e in text_bounds[:half]])
        split_b_tokens = np.concatenate([np.arange(s, e) for s, e in text_bounds[half:]])

        ckpt_results = {est: [] for est in ["mean", "median", "trimmed", "split_half"]}

        for l in range(L):
            logits = data[f"layer_{l}"]  # (T, M)

            # (a) Mean quality
            g_mean = compute_gamma_eff(logits, compute_quality_mean)
            ckpt_results["mean"].append(g_mean)

            # (b) Median quality
            g_median = compute_gamma_eff(logits, compute_quality_median)
            ckpt_results["median"].append(g_median)

            # (c) Trimmed mean quality
            g_trimmed = compute_gamma_eff(logits, compute_quality_trimmed)
            ckpt_results["trimmed"].append(g_trimmed)

            # (d) Split-half: quality from first 25 texts, load from last 25
            g_split = compute_gamma_eff_split(
                logits[split_a_tokens], logits[split_b_tokens]
            )
            ckpt_results["split_half"].append(g_split)

        results[ckpt] = {
            est: float(np.mean(vals)) for est, vals in ckpt_results.items()
        }

        print(f"  {ckpt:<30s}  mean={results[ckpt]['mean']:.1f}  "
              f"median={results[ckpt]['median']:.1f}  "
              f"trim={results[ckpt]['trimmed']:.1f}  "
              f"split={results[ckpt]['split_half']:.1f}", flush=True)

    return results


def main():
    t0 = time.time()
    print("=" * 70)
    print("Exp12: Quality estimator robustness")
    print("=" * 70)

    # Phase 1
    print("\n--- Phase 1: Extracting per-token logits ---", flush=True)
    phase1_extract()

    # Phase 2
    print("\n--- Phase 2: Computing γ_eff with 4 estimators ---", flush=True)
    results = phase2_analyze()

    # Summary
    print(f"\n{'='*70}")
    print("TRAJECTORY COMPARISON")
    print(f"{'='*70}")
    print(f"{'Checkpoint':<30s} {'Mean':>7} {'Median':>7} {'Trim':>7} {'Split':>7}")
    print("-" * 60)

    for ckpt in CHECKPOINTS:
        if ckpt not in results:
            continue
        r = results[ckpt]
        print(f"{ckpt:<30s} {r['mean']:>7.1f} {r['median']:>7.1f} "
              f"{r['trimmed']:>7.1f} {r['split_half']:>7.1f}")

    # Correlation between estimators
    ckpts_with_data = [c for c in CHECKPOINTS if c in results]
    for est in ["median", "trimmed", "split_half"]:
        mean_vals = [results[c]["mean"] for c in ckpts_with_data]
        alt_vals = [results[c][est] for c in ckpts_with_data]
        corr = np.corrcoef(mean_vals, alt_vals)[0, 1]
        print(f"  Correlation(mean, {est}): r = {corr:.3f}")

    # Save
    outpath = RESULTS_DIR / "exp12_quality_robustness.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
