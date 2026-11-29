"""Exp9: Per-token routing analysis — continuation spread + token-type MFG.

One model load, two analyses:

E3: Estimate continuation spread ε_l per layer
  - Group tokens by their top-1 expert at layer l
  - For each group, compute the average load at layer l+1
  - ε_l = max variation of downstream load across groups
  - Compare ε_l/(λ(1-ρ)) to observed L1 degradation

E4: Token-type MFG for late layers
  - Cluster tokens by gate logit patterns (k-means, K_types=4)
  - Compute per-cluster MFG equilibrium
  - Compare L1: type-dependent vs single-population vs uniform
"""

import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import softmax as scipy_softmax
from sklearn.cluster import KMeans

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe.params import MoEMFGParams
from moe.solver import solve_moe_mfg

RESULTS_DIR = Path(__file__).parent.parent / "results"
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
M = 64; K = 8; L = 16

CORPUS = [
    "The theory of general relativity describes gravity as the curvature of spacetime caused by mass and energy.",
    "DNA replication is a semiconservative process where each strand serves as a template for a new complementary strand.",
    "Transformer architectures revolutionized natural language processing through self-attention mechanisms.",
    "The Silk Road connected East Asia to the Mediterranean for over fifteen hundred years facilitating trade.",
    "Game theory analyzes strategic interactions between rational decision-makers with wide applications.",
    "Photovoltaic cells convert sunlight directly into electricity through the photovoltaic effect.",
    "The standard model of particle physics describes three of the four fundamental forces.",
    "Cloud computing has transformed how organizations deploy information technology infrastructure.",
    "The Magna Carta established the principle that the king was subject to law.",
    "Quantum computing exploits superposition and entanglement for exponentially faster calculations.",
    "The carbon cycle describes movement of carbon through atmosphere oceans biosphere and lithosphere.",
    "Federated learning enables model training across decentralized devices while keeping data local.",
    "The French Revolution fundamentally altered the political landscape of Europe.",
    "Reinforcement learning from human feedback trains language models to align with human preferences.",
    "Keynesian economics argues that aggregate demand drives economic output and employment.",
    "The water cycle continuously circulates water through evaporation condensation precipitation and runoff.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight.",
    "Neural network architectures have evolved from simple perceptrons to complex transformer models.",
    "The Renaissance marked a profound cultural transformation in European art and science.",
    "Climate change threatens coastal ecosystems through rising sea levels and ocean acidification.",
]


def fit_gamma(observed_load, q, M_val, lam=1.0):
    # NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
    # gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best = {"gamma": 0, "l1": np.inf, "mu": None}
    for g in np.logspace(-2, 2.5, 60):
        params = MoEMFGParams(M=M_val, gamma=g, lam=lam)
        sol = solve_moe_mfg(params, q_norm, verbose=False, max_iter=200)
        mu = sol.mu_flow[0]
        l1 = float(np.sum(np.abs(mu - observed_load)))
        if l1 < best["l1"]:
            best = {"gamma": g, "l1": l1, "mu": mu}
    return best


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    print("=" * 70)
    print("Exp9: Per-token routing analysis")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map="cpu",
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()

    # Extract per-token gate logits for ALL layers simultaneously
    gate_logits = {l: [] for l in range(L)}
    hooks = []
    for name, module in model.named_modules():
        if name.endswith(".mlp.gate"):
            layer_idx = int(name.split(".")[2])
            def make_hook(li):
                def fn(mod, inp, out):
                    gate_logits[li].append(out.detach().cpu().float().numpy())
                return fn
            hooks.append(module.register_forward_hook(make_hook(layer_idx)))

    total_tokens = 0
    for i, text in enumerate(CORPUS):
        inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
        total_tokens += inputs["input_ids"].shape[1]
        with torch.no_grad():
            model(input_ids=inputs["input_ids"])
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(CORPUS)} texts, {total_tokens} tokens")

    for h in hooks:
        h.remove()
    del model; import gc; gc.collect()
    print(f"Total tokens: {total_tokens}")

    # Concatenate per-token logits: shape (total_tokens, M) per layer
    per_token = {}
    for l in range(L):
        arrays = []
        for cap in gate_logits[l]:
            if len(cap.shape) == 3:
                cap = cap[0]
            arrays.append(cap)
        per_token[l] = np.concatenate(arrays, axis=0)  # (T, M)
        assert per_token[l].shape == (total_tokens, M), f"Layer {l}: {per_token[l].shape}"

    print(f"Per-token data: {total_tokens} tokens × {M} experts × {L} layers")

    # ================================================================
    # E3: Continuation spread ε_l
    # ================================================================
    print(f"\n{'='*70}")
    print("E3: Continuation spread ε_l")
    print(f"{'='*70}")

    # For each layer l, group tokens by their top-1 expert at layer l
    # Then check how the average load at layer l+1 varies across groups
    epsilon_results = []

    print(f"{'Lay':>3} {'ε_l':>8} {'ε_l/λ':>8} {'L1_obs':>8} {'bound':>8} {'ratio':>8}")
    print("-" * 50)

    for l in range(L - 1):
        probs_l = scipy_softmax(per_token[l], axis=-1)      # (T, M)
        probs_l1 = scipy_softmax(per_token[l + 1], axis=-1)  # (T, M)

        # Top-1 expert assignment at layer l
        top1_l = np.argmax(probs_l, axis=-1)  # (T,)

        # Average load at layer l+1, conditioned on expert choice at layer l
        conditional_loads = []
        for expert_i in range(M):
            mask = top1_l == expert_i
            if mask.sum() >= 2:  # need at least 2 tokens in group
                avg_load_l1 = probs_l1[mask].mean(axis=0)  # (M,)
                conditional_loads.append(avg_load_l1)

        if len(conditional_loads) < 2:
            epsilon_results.append({"layer": l, "epsilon": 0, "note": "too few groups"})
            continue

        # ε_l = max L1 distance between any conditional load and the overall average
        overall_load_l1 = probs_l1.mean(axis=0)
        deviations = [np.sum(np.abs(cl - overall_load_l1)) for cl in conditional_loads]
        epsilon_l = float(np.max(deviations))

        # Compare to observed L1 degradation
        # Use exp4 data for the observed L1 at layer l+1
        lam = 1.0
        rho_approx = 0.5  # conservative estimate
        bound = epsilon_l / (lam * (1 - rho_approx))

        # Load observed L1 from exp4
        with open(RESULTS_DIR / "exp4_scaled_validation.json") as f:
            exp4 = json.load(f)
        l1_obs = exp4["part_a"][l + 1]["l1_mfg_train"]

        ratio = bound / l1_obs if l1_obs > 0 else float('inf')

        epsilon_results.append({
            "layer": l,
            "epsilon": epsilon_l,
            "epsilon_over_lambda": epsilon_l / lam,
            "bound": bound,
            "l1_observed": l1_obs,
            "bound_to_l1_ratio": ratio,
            "n_groups": len(conditional_loads),
        })

        print(f"{l:>3} {epsilon_l:>8.4f} {epsilon_l/lam:>8.4f} {l1_obs:>8.4f} "
              f"{bound:>8.4f} {ratio:>8.2f}")

    # Correlation between ε_l and L1 degradation
    eps_vals = [r["epsilon"] for r in epsilon_results if "epsilon" in r and r["epsilon"] > 0]
    l1_vals = [r["l1_observed"] for r in epsilon_results if "l1_observed" in r and r["epsilon"] > 0]
    if len(eps_vals) > 3:
        from scipy.stats import pearsonr
        corr, pval = pearsonr(eps_vals, l1_vals)
        print(f"\nCorrelation(ε_l, L1_observed): r={corr:.3f}, p={pval:.4f}")
        if corr > 0.3 and pval < 0.05:
            print("  → ε_l PREDICTS where the decomposition degrades!")
        else:
            print("  → Weak correlation — ε_l alone doesn't explain degradation")

    # ================================================================
    # E4: Token-type MFG
    # ================================================================
    print(f"\n{'='*70}")
    print("E4: Token-type MFG (K_types=4 clusters)")
    print(f"{'='*70}")

    K_TYPES = 4
    type_results = []

    print(f"{'Lay':>3} {'L1_single':>10} {'L1_type':>10} {'L1_unif':>10} {'improv':>8}")
    print("-" * 50)

    for l in range(L):
        logits_l = per_token[l]  # (T, M)
        probs_l = scipy_softmax(logits_l, axis=-1)

        # Overall load and quality
        overall_load = probs_l.mean(axis=0)
        overall_q = logits_l.mean(axis=0)

        # Single-population MFG fit
        best_single = fit_gamma(overall_load, overall_q, M)
        l1_single = best_single["l1"]

        # Uniform baseline
        uniform = np.ones(M) / M
        l1_uniform = float(np.sum(np.abs(uniform - overall_load)))

        # Cluster tokens by logit patterns
        kmeans = KMeans(n_clusters=K_TYPES, random_state=42, n_init=3, max_iter=100)
        labels = kmeans.fit_predict(logits_l)

        # Per-cluster MFG equilibrium
        cluster_loads = []
        cluster_weights = []
        for k in range(K_TYPES):
            mask = labels == k
            n_k = mask.sum()
            if n_k < 5:
                continue
            weight = n_k / len(labels)
            load_k = probs_l[mask].mean(axis=0)
            q_k = logits_l[mask].mean(axis=0)
            best_k = fit_gamma(load_k, q_k, M)
            cluster_loads.append(best_k["mu"] * weight)
            cluster_weights.append(weight)

        # Type-dependent predicted load = weighted sum of per-cluster equilibria
        if cluster_loads:
            type_pred = np.sum(cluster_loads, axis=0)
            # Renormalize (should be close to 1 already)
            type_pred = type_pred / type_pred.sum()
            l1_type = float(np.sum(np.abs(type_pred - overall_load)))
        else:
            l1_type = l1_single  # fallback

        improvement = (l1_single - l1_type) / l1_single * 100 if l1_single > 0 else 0

        type_results.append({
            "layer": l,
            "l1_single": l1_single,
            "l1_type": l1_type,
            "l1_uniform": l1_uniform,
            "improvement_pct": improvement,
            "n_clusters_used": len(cluster_loads),
        })

        flag = "✓" if l1_type < l1_single else ""
        print(f"{l:>3} {l1_single:>10.4f} {l1_type:>10.4f} {l1_uniform:>10.4f} "
              f"{improvement:>7.1f}% {flag}")

    # Summary
    early = [r for r in type_results if r["layer"] < 7]
    late = [r for r in type_results if r["layer"] >= 7]

    print(f"\nSummary:")
    if early:
        avg_imp_early = np.mean([r["improvement_pct"] for r in early])
        print(f"  Early layers (0-6):  mean improvement = {avg_imp_early:.1f}%")
    if late:
        avg_imp_late = np.mean([r["improvement_pct"] for r in late])
        print(f"  Late layers (7-15):  mean improvement = {avg_imp_late:.1f}%")

    type_wins = sum(1 for r in type_results if r["l1_type"] < r["l1_single"])
    print(f"  Type-dependent wins: {type_wins}/{L} layers")

    # Save
    results = {
        "model": MODEL_NAME,
        "total_tokens": total_tokens,
        "n_texts": len(CORPUS),
        "K_types": K_TYPES,
        "epsilon_results": epsilon_results,
        "type_results": type_results,
    }
    outpath = RESULTS_DIR / "exp9_per_token_analysis.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
