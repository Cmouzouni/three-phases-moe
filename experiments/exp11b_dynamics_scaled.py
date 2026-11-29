"""Exp11b: Scaled training dynamics with bootstrap CIs.

Same checkpoints as exp11 but with 50 texts and bootstrap confidence intervals.
Checkpoints are cached from exp11 so no downloads needed.
"""

import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import softmax as scipy_softmax

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe.params import MoEMFGParams
from moe.solver import solve_moe_mfg
from moe.theory import gamma_c, expert_quality_spread

RESULTS_DIR = Path(__file__).parent.parent / "results"
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
M = 64; K = 8; L = 16

CHECKPOINTS = [
    "step5000-tokens20B",
    "step10000-tokens41B",
    "step25000-tokens104B",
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

# 50 diverse texts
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
    "Homomorphic encryption allows computations on encrypted data without decryption.",
    "Graph neural networks extend deep learning to graph-structured data.",
    "Mixture of experts architectures scale model capacity through conditional computation.",
    "Retrieval augmented generation combines language models with external knowledge bases.",
    "The Industrial Revolution transformed society from agrarian economy to machine manufacturing.",
    "The printing press democratized knowledge by making books affordable.",
    "Ancient Egyptian civilization developed hieroglyphic writing and monumental architecture.",
    "Jazz emerged blending African rhythms blues harmonies and European instrumentation.",
    "The efficient market hypothesis posits that asset prices reflect all available information.",
    "Prospect theory demonstrates that people weight probabilities nonlinearly under uncertainty.",
    "Public choice theory models politicians and voters as rational self-interested agents.",
    "Biodiversity hotspots are regions with exceptional concentrations of endemic species.",
    "The nitrogen cycle involves transformation of nitrogen between atmospheric and terrestrial systems.",
    "Keystone species have disproportionately large effects on their ecosystems.",
    "The ozone layer absorbs most ultraviolet radiation protecting life on Earth.",
    "Mycorrhizal networks connect trees through underground fungal filaments.",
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
]


# NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
# gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
def fit_gamma_fast(observed_load, q, M_val, lam=1.0):
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best_g, best_l1 = 0.01, np.inf
    for g in np.logspace(-2, 2.5, 40):
        params = MoEMFGParams(M=M_val, gamma=g, lam=lam)
        sol = solve_moe_mfg(params, q_norm, verbose=False, max_iter=150)
        l1 = float(np.sum(np.abs(sol.mu_flow[0] - observed_load)))
        if l1 < best_l1:
            best_l1 = l1; best_g = g
    return best_g, best_l1


def extract_per_text_stats(model, tokenizer, texts):
    """Extract per-text, per-layer routing statistics."""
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

    total_tokens = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", max_length=64, truncation=True)
        total_tokens += inputs["input_ids"].shape[1]
        with torch.no_grad():
            model(input_ids=inputs["input_ids"])

    for h in hooks:
        h.remove()

    # Per-text loads and quality per layer
    per_text_data = {l: [] for l in range(L)}
    for l in range(L):
        for cap in gate_logits[l]:
            if len(cap.shape) == 3:
                cap = cap[0]
            probs = scipy_softmax(cap, axis=-1)
            load = probs.mean(axis=0)
            q = cap.mean(axis=0)
            per_text_data[l].append({"load": load, "q": q})

    return per_text_data, total_tokens


def compute_stats_from_texts(per_text_data, text_indices):
    """Compute aggregate stats from a subset of texts (for bootstrap)."""
    layer_stats = []
    for l in range(L):
        loads = np.array([per_text_data[l][i]["load"] for i in text_indices])
        qs = np.array([per_text_data[l][i]["q"] for i in text_indices])
        avg_load = loads.mean(axis=0)
        avg_q = qs.mean(axis=0)

        q_norm = avg_q / (np.abs(avg_q).mean() + 1e-10)
        B0 = expert_quality_spread(q_norm)
        gc = gamma_c(M, q_norm)
        g_fit, l1 = fit_gamma_fast(avg_load, avg_q, M)

        safe = avg_load[avg_load > 1e-15]
        entropy = float(-np.sum(safe * np.log(safe)) / np.log(M))
        maxvio = M * float(np.max(avg_load)) - 1

        layer_stats.append({
            "gamma_eff": g_fit, "B0": float(B0), "gamma_c": float(gc),
            "entropy": entropy, "maxvio": maxvio, "l1": l1,
        })
    return layer_stats


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    N_BOOTSTRAP = 50

    print("=" * 70)
    print(f"Exp11b: Scaled dynamics ({len(CORPUS)} texts, {N_BOOTSTRAP} bootstrap)")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    all_results = []

    for i, ckpt in enumerate(CHECKPOINTS):
        print(f"\n--- Checkpoint {i+1}/{len(CHECKPOINTS)}: {ckpt} ---")
        t_ckpt = time.time()

        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, revision=ckpt if ckpt != "main" else None,
                dtype=torch.float16, device_map="cpu",
                trust_remote_code=True, low_cpu_mem_usage=True,
            )
            model.eval()
        except Exception as e:
            print(f"  SKIP: {e}")
            all_results.append({"checkpoint": ckpt, "error": str(e)})
            continue

        per_text_data, n_tokens = extract_per_text_stats(model, tokenizer, CORPUS)
        del model; import gc; gc.collect()

        n_texts = len(CORPUS)
        all_indices = list(range(n_texts))

        # Point estimate (all texts)
        point_stats = compute_stats_from_texts(per_text_data, all_indices)
        valid = [s for s in point_stats if s is not None]
        avg = lambda key: np.mean([s[key] for s in valid])

        # Bootstrap CIs
        rng = np.random.default_rng(42)
        boot_gammas = []
        boot_B0s = []
        boot_entropies = []

        for b in range(N_BOOTSTRAP):
            boot_idx = rng.choice(n_texts, size=n_texts, replace=True).tolist()
            boot_stats = compute_stats_from_texts(per_text_data, boot_idx)
            boot_valid = [s for s in boot_stats if s is not None]
            boot_gammas.append(np.mean([s["gamma_eff"] for s in boot_valid]))
            boot_B0s.append(np.mean([s["B0"] for s in boot_valid]))
            boot_entropies.append(np.mean([s["entropy"] for s in boot_valid]))

        gamma_ci = (np.percentile(boot_gammas, 2.5), np.percentile(boot_gammas, 97.5))
        B0_ci = (np.percentile(boot_B0s, 2.5), np.percentile(boot_B0s, 97.5))
        ent_ci = (np.percentile(boot_entropies, 2.5), np.percentile(boot_entropies, 97.5))

        result = {
            "checkpoint": ckpt,
            "n_tokens": n_tokens,
            "n_texts": n_texts,
            "avg_gamma_eff": avg("gamma_eff"),
            "gamma_eff_ci": list(gamma_ci),
            "avg_B0": avg("B0"),
            "B0_ci": list(B0_ci),
            "avg_entropy": avg("entropy"),
            "entropy_ci": list(ent_ci),
            "avg_maxvio": avg("maxvio"),
            "avg_gamma_c": avg("gamma_c"),
            "layers_above_gc": sum(1 for s in valid if s["gamma_eff"] > s["gamma_c"]),
        }
        all_results.append(result)

        elapsed = time.time() - t_ckpt
        print(f"  γ_eff={result['avg_gamma_eff']:.1f} [{gamma_ci[0]:.1f}, {gamma_ci[1]:.1f}], "
              f"B₀={result['avg_B0']:.2f}, H={result['avg_entropy']:.3f}, "
              f">γc={result['layers_above_gc']}/16 ({elapsed:.0f}s)")

    # Summary
    print(f"\n{'='*70}")
    print("DYNAMICS WITH CIs")
    print(f"{'='*70}")
    print(f"{'Checkpoint':<28} {'γ_eff':>6} {'[95% CI]':>16} {'B₀':>6} {'H':>6} {'>γc':>4}")
    print("-" * 70)
    for r in all_results:
        if "error" in r:
            continue
        ci = r["gamma_eff_ci"]
        print(f"{r['checkpoint']:<28} {r['avg_gamma_eff']:>6.1f} [{ci[0]:>6.1f}, {ci[1]:>6.1f}] "
              f"{r['avg_B0']:>6.2f} {r['avg_entropy']:>6.3f} {r['layers_above_gc']:>4}")

    outpath = RESULTS_DIR / "exp11b_dynamics_scaled.json"
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
