"""Dense OLMoE-0924 sampling + OLMoE-0125 annealing checkpoints."""
import json, time, torch, numpy as np
from scipy.special import softmax as scipy_softmax
from transformers import AutoModelForCausalLM, AutoTokenizer

M = 64; L = 16

CORPUS = [
    "The theory of general relativity describes gravity as the curvature of spacetime.",
    "DNA replication is a semiconservative process where each strand serves as a template.",
    "Transformer architectures revolutionized natural language processing.",
    "The Silk Road connected East Asia to the Mediterranean facilitating trade.",
    "Game theory analyzes strategic interactions between rational decision-makers.",
    "Cloud computing has transformed information technology infrastructure.",
    "The carbon cycle describes movement of carbon through the biosphere.",
    "The French Revolution fundamentally altered the political landscape of Europe.",
    "Keynesian economics argues aggregate demand drives economic output.",
    "Climate change threatens coastal ecosystems through rising sea levels.",
    "The electromagnetic spectrum spans from radio waves to gamma rays.",
    "Superconductivity occurs when materials exhibit zero electrical resistance.",
    "The human immune system employs innate and adaptive defense mechanisms.",
    "Catalysis accelerates chemical reactions by lowering activation energy barriers.",
    "Container orchestration platforms automate application deployment.",
    "Graph neural networks extend deep learning to graph-structured data.",
    "The Industrial Revolution transformed society to machine manufacturing.",
    "The printing press democratized knowledge by making books affordable.",
    "The efficient market hypothesis says prices reflect all information.",
    "Biodiversity hotspots have exceptional concentrations of endemic species.",
    "Behavioral economics challenges perfect rationality through cognitive biases.",
    "Antibiotics transformed medicine since Fleming's discovery of penicillin.",
    "Neuroscience revealed the brain contains eighty-six billion neurons.",
    "Artificial intelligence progressed from symbolic approaches to deep learning.",
    "Environmental conservation balances development with ecological preservation.",
    "Linguistics studies the structure and evolution of human language.",
    "Computing spans from Babbage's engine to modern quantum processors.",
    "Evolution by natural selection explains population changes through survival.",
    "Black holes form when massive stars collapse under their own gravity.",
    "The periodic table organizes elements by atomic number revealing patterns.",
]

def fit_gamma(load, q, M_val, lam=1.0):
    # NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
    # gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
    q_n = q / (np.abs(q).mean() + 1e-10)
    best_g, best_l1 = 0.01, np.inf
    for g in np.logspace(-2, 2.5, 40):
        mu = np.ones(M_val) / M_val
        for _ in range(200):
            logits = (q_n - g * mu) / lam
            mu_new = scipy_softmax(logits)
            if np.sum(np.abs(mu_new - mu)) < 1e-8: break
            mu = 0.3 * mu_new + 0.7 * mu
        l1 = float(np.sum(np.abs(mu - load)))
        if l1 < best_l1: best_l1 = l1; best_g = g
    return best_g, best_l1

def process_checkpoint(model_name, revision, tokenizer, texts):
    print(f"  Loading {revision}...")
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=torch.float16,
            device_map="cpu", trust_remote_code=True, low_cpu_mem_usage=True)
        model.eval()
    except Exception as e:
        print(f"  FAILED: {e}")
        return None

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

    for h in hooks: h.remove()
    del model; import gc; gc.collect()

    layer_stats = []
    for l in range(L):
        arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
        if not arrays: continue
        logits = np.concatenate(arrays, axis=0)
        M_l = logits.shape[-1]
        probs = scipy_softmax(logits, axis=-1)
        load = probs.mean(axis=0); q = logits.mean(axis=0)
        q_n = q / (np.abs(q).mean() + 1e-10)
        B0 = float(np.max(q_n) - np.min(q_n))
        gc_val = M_l * B0 / max(M_l - 1, 1)
        g_fit, _ = fit_gamma(load, q, M_l)
        safe = load[load > 1e-15]
        entropy = float(-np.sum(safe * np.log(safe)) / np.log(M_l))
        maxvio = M_l * float(np.max(load)) - 1
        layer_stats.append({"gamma_eff": g_fit, "B0": B0, "gamma_c": gc_val,
                           "entropy": entropy, "maxvio": maxvio})

    valid = [s for s in layer_stats if s is not None]
    if not valid: return None
    avg = lambda k: float(np.mean([s[k] for s in valid]))
    above = sum(1 for s in valid if s["gamma_eff"] > s["gamma_c"])

    elapsed = time.time() - t0
    result = {"revision": revision, "n_tokens": total_tokens,
              "avg_gamma_eff": avg("gamma_eff"), "avg_B0": avg("B0"),
              "avg_entropy": avg("entropy"), "avg_maxvio": avg("maxvio"),
              "avg_gamma_c": avg("gamma_c"), "layers_above_gc": above}
    print(f"  γ_eff={result['avg_gamma_eff']:.1f}, B₀={result['avg_B0']:.2f}, "
          f"H={result['avg_entropy']:.3f}, MV={result['avg_maxvio']:.2f} ({elapsed:.0f}s)")
    return result

def main():
    print("=" * 60)
    print("OLMoE Dense Sampling + Annealing Checkpoints")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained("allenai/OLMoE-1B-7B-0924")

    # Part 1: Dense sampling of OLMoE-0924 surge region
    dense_checkpoints = [
        "step15000-tokens62B",
        "step20000-tokens83B",
        "step30000-tokens125B",
        "step35000-tokens146B",
        "step40000-tokens167B",
        "step45000-tokens188B",
    ]

    print("\n--- Part 1: Dense OLMoE-0924 surge sampling ---")
    dense_results = []
    for rev in dense_checkpoints:
        r = process_checkpoint("allenai/OLMoE-1B-7B-0924", rev, tokenizer, CORPUS)
        if r: dense_results.append(r)
        with open("olmoe_dense_results.json", "w") as f:
            json.dump({"dense_0924": dense_results}, f, indent=2, default=float)

    # Part 2: OLMoE-0125 annealing checkpoints
    print("\n--- Part 2: OLMoE-0125 annealing checkpoints ---")
    # List available branches
    from huggingface_hub import list_repo_refs
    refs = list_repo_refs("allenai/OLMoE-1B-7B-0125")
    branches = sorted([b.name for b in refs.branches if "step" in b.name])
    print(f"  Available: {branches}")

    tokenizer_0125 = AutoTokenizer.from_pretrained("allenai/OLMoE-1B-7B-0125")
    anneal_results = []
    for rev in branches[:10]:  # limit to 10 to manage time
        r = process_checkpoint("allenai/OLMoE-1B-7B-0125", rev, tokenizer_0125, CORPUS)
        if r: anneal_results.append(r)
        with open("olmoe_dense_results.json", "w") as f:
            json.dump({"dense_0924": dense_results, "anneal_0125": anneal_results},
                     f, indent=2, default=float)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print("\nDense 0924 (surge region):")
    for r in dense_results:
        print(f"  {r['revision']:<30} γ={r['avg_gamma_eff']:>6.1f} B₀={r['avg_B0']:.2f} H={r['avg_entropy']:.3f}")
    print("\nAnnealing 0125:")
    for r in anneal_results:
        print(f"  {r['revision']:<30} γ={r['avg_gamma_eff']:>6.1f} B₀={r['avg_B0']:.2f} H={r['avg_entropy']:.3f}")

    print(f"\nSaved to olmoe_dense_results.json")

if __name__ == "__main__":
    main()
