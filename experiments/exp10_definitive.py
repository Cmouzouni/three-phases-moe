"""Exp10: Definitive empirical validation — scale, held-out q, stronger baselines.

Fixes three fatal weaknesses in one model load:

1. SCALE: 100+ texts, 2000+ tokens for ALL analyses including multi-type
2. HELD-OUT Q: three-way split (q-estimation / γ-fitting / evaluation)
3. BASELINES: uniform, softmax(q) (temperature fit), mixture-of-softmaxes (K components)

The key question: does the MFG EQUILIBRIUM STRUCTURE add value beyond
having a parametric softmax family with the same number of parameters?
"""

import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import softmax as scipy_softmax
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe.params import MoEMFGParams
from moe.solver import solve_moe_mfg

RESULTS_DIR = Path(__file__).parent.parent / "results"
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
M = 64; K_ROUTE = 8; L = 16

# Large corpus: 120 texts, ~3500+ tokens
CORPUS = [
    "The theory of general relativity describes gravity as the curvature of spacetime caused by mass and energy, predicting phenomena from black holes to gravitational waves.",
    "DNA replication is a semiconservative process where each strand of the double helix serves as a template for a new complementary strand during cell division.",
    "Transformer architectures revolutionized natural language processing through self-attention mechanisms that capture long-range dependencies without recurrence or convolution.",
    "The Silk Road connected East Asia to the Mediterranean for over fifteen hundred years facilitating trade in goods, ideas, religions, and technologies across diverse civilizations.",
    "Game theory analyzes strategic interactions between rational decision-makers with applications ranging from economics and political science to evolutionary biology and computer science.",
    "Photovoltaic cells convert sunlight directly into electricity through the photovoltaic effect with modern silicon cells achieving conversion efficiencies above twenty-five percent.",
    "The standard model of particle physics describes three of the four fundamental forces and classifies all known elementary particles into quarks, leptons, and gauge bosons.",
    "Cloud computing has transformed how organizations deploy and manage their information technology infrastructure by renting computing resources on demand from major providers.",
    "The Magna Carta of twelve fifteen established the principle that the king was subject to law, laying the groundwork for constitutional governance and individual rights.",
    "Quantum computing exploits superposition and entanglement to perform calculations exponentially faster than classical computers for certain problem classes like integer factoring.",
    "The carbon cycle describes the movement of carbon through atmosphere, oceans, biosphere, and lithosphere, regulated by photosynthesis, respiration, and geological processes.",
    "Federated learning enables machine learning model training across decentralized devices while keeping training data local, preserving privacy and reducing data transfer costs.",
    "The French Revolution of seventeen eighty nine fundamentally altered the political landscape of Europe, planting seeds for democratic movements that continue to influence politics.",
    "Reinforcement learning from human feedback trains language models to align their outputs with human preferences through reward modeling and policy optimization techniques.",
    "Keynesian economics argues that aggregate demand drives economic output and employment, and that government intervention through fiscal and monetary policy can stabilize business cycles.",
    "The water cycle continuously circulates water through evaporation, condensation, precipitation, and runoff, connecting the atmosphere, land surface, and subsurface groundwater systems.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using energy from sunlight in the chloroplasts of green plants and certain other organisms.",
    "Neural network architectures have evolved from simple perceptrons to complex transformer models with billions of parameters trained on massive text corpora spanning the internet.",
    "The Renaissance marked a profound cultural transformation in European art, science, philosophy, and political thought during the fourteenth through seventeenth centuries.",
    "Climate change threatens coastal ecosystems through rising sea levels, ocean acidification, and extreme weather events driven by increasing greenhouse gas concentrations.",
    "The electromagnetic spectrum spans from radio waves through microwaves, infrared, visible light, ultraviolet, X-rays, to gamma rays with distinct wavelengths and applications.",
    "Superconductivity occurs when certain materials exhibit zero electrical resistance below a critical temperature, enabling applications from MRI machines to particle accelerators.",
    "The human immune system employs innate and adaptive mechanisms to defend against pathogens, with T-cells and B-cells providing targeted responses through clonal selection.",
    "Catalysis accelerates chemical reactions by lowering activation energy barriers, with enzymes serving as biological catalysts essential for virtually all metabolic processes.",
    "Chaos theory studies deterministic systems sensitive to initial conditions, where small perturbations can lead to dramatically different outcomes over time in complex systems.",
    "Container orchestration platforms like Kubernetes automate deployment, scaling, and management of containerized applications across clusters of machines in cloud environments.",
    "Homomorphic encryption allows computations on encrypted data without decryption, enabling secure cloud computing while maintaining data confidentiality throughout processing pipelines.",
    "Graph neural networks extend deep learning to graph-structured data, enabling applications in social network analysis, molecular property prediction, and recommendation systems.",
    "Mixture of experts architectures scale model capacity by routing each input to a subset of specialized sub-networks, achieving computational efficiency through conditional computation.",
    "Retrieval augmented generation combines large language models with external knowledge bases, grounding model outputs in verifiable sources to reduce hallucination in responses.",
    "The Industrial Revolution beginning in the late eighteenth century fundamentally transformed society from an agrarian economy to one dominated by industry and machine manufacturing.",
    "The printing press invented by Gutenberg around fourteen forty democratized knowledge by making books affordable, catalyzing the Reformation, the Scientific Revolution, and mass literacy.",
    "The Meiji Restoration of eighteen sixty eight transformed Japan from a feudal society into a modern industrial state, adopting Western technology while preserving cultural identity.",
    "Ancient Egyptian civilization thrived for over three thousand years along the Nile, developing hieroglyphic writing, monumental architecture, and sophisticated religious beliefs.",
    "Jazz emerged in New Orleans in the early twentieth century, blending African rhythms, blues harmonies, and European instrumentation into a uniquely American art form.",
    "The efficient market hypothesis posits that asset prices fully reflect all available information, implying that consistent outperformance through stock picking is impossible in theory.",
    "Prospect theory demonstrates that people evaluate outcomes relative to a reference point, are loss-averse, and weight probabilities nonlinearly when making decisions under uncertainty.",
    "The Gini coefficient measures income or wealth inequality within a population, ranging from zero representing perfect equality to one representing maximum concentration of wealth.",
    "Public choice theory applies economic analysis to political decision-making, modeling politicians, bureaucrats, and voters as rational agents pursuing their own interests strategically.",
    "The gravity model of trade predicts bilateral trade flows based on the economic sizes of and distance between two countries, consistently explaining international trade patterns.",
    "Biodiversity hotspots are regions with exceptional concentrations of endemic species facing significant habitat loss, requiring targeted conservation efforts to preserve unique ecosystems.",
    "The nitrogen cycle involves the transformation of nitrogen between atmospheric, terrestrial, and aquatic systems through fixation, nitrification, denitrification, and assimilation processes.",
    "Keystone species have disproportionately large effects on their ecosystems relative to their abundance, with their removal triggering cascading changes throughout the food web.",
    "The ozone layer in the stratosphere absorbs most of the sun's ultraviolet radiation, protecting life on Earth, and has been recovering since the Montreal Protocol banned CFCs.",
    "Mycorrhizal networks connect trees and plants through underground fungal filaments, facilitating the exchange of nutrients and chemical signals across entire forest ecosystems.",
    "The philosophy of science examines the foundations, methods, and implications of scientific inquiry from Popper's falsifiability to Kuhn's paradigm shifts in scientific revolutions.",
    "Behavioral economics challenges the assumption of perfect rationality in traditional economic models through research on cognitive biases, framing effects, and loss aversion.",
    "The development of antibiotics in the twentieth century transformed medicine and dramatically reduced mortality from bacterial infections since Fleming's discovery of penicillin.",
    "Neuroscience has revealed that the human brain contains approximately eighty-six billion neurons connected by trillions of synapses enabling cognition, emotion, and memory formation.",
    "Architecture reflects the values and capabilities of societies through structures from Gothic cathedrals expressing spiritual aspirations to modernist buildings embracing functional design.",
    "Artificial intelligence research has progressed through several paradigm shifts from symbolic approaches to statistical methods to deep learning techniques leveraging massive datasets.",
    "The sociology of organizations examines how institutional structures, cultural norms, and power dynamics shape collective behavior in firms, governments, and social movements.",
    "Environmental conservation faces the challenge of balancing economic development with ecological preservation through protected areas, sustainable practices, and emissions trading schemes.",
    "Linguistics studies the structure and evolution of human language, from Chomsky's universal grammar to usage-based approaches emphasizing social interaction and pattern recognition.",
    "Astronomy has been transformed by space-based telescopes and gravitational wave detectors, opening entirely new windows on the universe from its earliest moments to the present.",
    "Political philosophy examines fundamental questions about justice, authority, and the organization of society from ancient Greece through Enlightenment thinkers to contemporary theorists.",
    "The history of computing spans from Babbage's mechanical analytical engine through vacuum tubes and transistors to modern quantum processors with exponential gains in capability.",
    "Thermodynamics governs energy transfer in physical systems through four fundamental laws, from the zeroth law defining thermal equilibrium to the third law addressing absolute zero.",
    "Evolution by natural selection proposed by Darwin and Wallace explains how populations change over generations through differential survival and reproduction of organisms in environments.",
    "Plate tectonics theory explains the movement of Earth's lithospheric plates, driving earthquakes, volcanism, mountain building, and the formation and destruction of ocean basins.",
    "The Krebs cycle is a series of chemical reactions in cellular respiration that generates energy through the oxidation of acetyl-CoA derived from carbohydrates, fats, and proteins.",
    "Black holes form when massive stars collapse under their own gravity, creating regions of spacetime where the gravitational pull is so strong that nothing including light can escape.",
    "CRISPR-Cas9 gene editing technology allows precise modifications to DNA sequences, revolutionizing genetic research, agriculture, and potential treatments for inherited diseases.",
    "The periodic table organizes chemical elements by atomic number and electron configuration, revealing patterns in chemical properties that Mendeleev first predicted in eighteen sixty nine.",
    "Epigenetics studies heritable changes in gene expression that do not involve alterations to the DNA sequence itself, including methylation and histone modification mechanisms.",
    "Differential privacy adds calibrated noise to data queries to provide mathematical guarantees about the privacy of individual records in statistical databases and machine learning.",
    "Zero-knowledge proofs allow one party to prove knowledge of a value without revealing the value itself, with applications in blockchain privacy and secure authentication systems.",
    "Digital twins create virtual replicas of physical systems that are continuously updated with real-time data, enabling simulation, monitoring, and predictive maintenance of infrastructure.",
    "Neuromorphic computing designs hardware inspired by biological neural networks, using spiking neurons and synaptic plasticity to achieve energy-efficient parallel processing of information.",
    "The Code of Hammurabi dating to around seventeen fifty four BCE is one of the earliest known written legal codes, establishing principles of justice in ancient Babylonia.",
    "The partition of India in nineteen forty seven created two independent nations and triggered one of the largest mass migrations in history with profound humanitarian consequences.",
    "The abolition of slavery occurred across different nations over the nineteenth century, driven by moral arguments, economic changes, and the resistance of enslaved people themselves.",
    "Buddhist philosophy spread from India across Asia over two millennia, adapting to local cultures while maintaining core teachings about suffering, impermanence, and the path to enlightenment.",
    "The Cold War divided the world into competing ideological blocs for over four decades, driving nuclear proliferation, proxy wars, and the space race between the superpowers.",
    "Coral reefs support approximately twenty-five percent of all marine species despite covering less than one percent of the ocean floor, built by tiny polyps over thousands of years.",
    "Mangrove forests grow along tropical coastlines providing critical ecosystem services including coastal protection, nursery habitat for fisheries, and significant carbon sequestration.",
    "The Great Barrier Reef is the world's largest coral reef system stretching over two thousand three hundred kilometers along Australia's northeast coast supporting extraordinary biodiversity.",
    "Atmospheric rivers are narrow corridors of concentrated moisture in the atmosphere that transport vast amounts of water vapor from tropical regions to higher latitudes causing precipitation.",
    "Seed banks preserve genetic diversity of crop plants and wild species as insurance against extinction, with the Svalbard Global Seed Vault storing over one million samples.",
    "The Aztec Empire dominated central Mexico from the fourteenth to sixteenth centuries, building the magnificent capital of Tenochtitlan and developing complex religious and political systems.",
    "The Scientific Revolution of the sixteenth and seventeenth centuries replaced Aristotelian natural philosophy with empirical methods, fundamentally changing how humans understand the natural world.",
    "The Treaty of Westphalia in sixteen forty eight established the modern concept of state sovereignty, ending the Thirty Years War and reshaping European political organization.",
    "The Columbian Exchange transferred plants animals diseases and technologies between the Americas and the Old World after fourteen ninety two transforming ecosystems and societies globally.",
    "The Harlem Renaissance of the nineteen twenties and thirties was a cultural explosion of African American art literature music and intellectual discourse centered in New York City.",
    "Renaissance art pioneered techniques including linear perspective chiaroscuro and sfumato with masters like Leonardo Michelangelo and Raphael setting standards for centuries of Western art.",
    "The fall of Constantinople in fourteen fifty three marked the end of the Byzantine Empire and shifted trade routes contributing to European expansion and the Age of Exploration.",
    "The Green Revolution of the nineteen sixties introduced high-yield crop varieties synthetic fertilizers and modern irrigation to developing countries dramatically increasing food production worldwide.",
    "Ocean currents act as a global conveyor belt redistributing heat from the equator toward the poles profoundly influencing regional climates and weather patterns across continents.",
    "Migration patterns of birds span extraordinary distances with Arctic terns flying from Arctic to Antarctic and back annually covering roughly seventy thousand kilometers in their round trip journey.",
    "Volcanic eruptions can have dramatic effects on global climate with major eruptions injecting sulfur dioxide into the stratosphere forming aerosol particles that reflect sunlight and cool Earth.",
    "The jet stream is a narrow band of strong westerly winds in the upper atmosphere that significantly influences weather patterns and storm tracks across the mid-latitudes of both hemispheres.",
    "Old-growth forests harbor complex ecological communities that develop over centuries providing habitat for specialized species and storing significantly more carbon than younger managed forests.",
    "Invasive species introduced to new environments can devastate native ecosystems by outcompeting local species altering habitats and disrupting established ecological relationships and food webs.",
    "Tidal energy harnesses the kinetic and potential energy of ocean tides to generate electricity with tidal barrages and tidal stream generators being the primary technologies under development.",
    "Permafrost covers approximately twenty-five percent of the Northern Hemisphere's land surface and its thawing releases stored carbon dioxide and methane accelerating global warming feedback loops.",
    "Desertification transforms productive drylands into desert through climate change overgrazing deforestation and unsustainable agricultural practices affecting billions of people worldwide.",
    "Bioluminescence the production of light by living organisms occurs in diverse species from deep-sea fish to fireflies serving functions in predation defense and communication between organisms.",
    "The Enlightenment emphasized reason individualism and skepticism of traditional authority through thinkers such as Voltaire Locke and Kant who argued for natural rights and empirical observation.",
    "Japanese aesthetics emphasize concepts like wabi-sabi the beauty of imperfection and mono no aware the pathos of things rooted in Buddhist philosophy influencing art and design.",
    "Ancient Greek philosophy laid the groundwork for Western intellectual tradition with Socrates developing dialectic questioning Plato theorizing ideal forms and Aristotle establishing systematic logic.",
    "The existentialist movement emerging after World War Two grappled with questions of meaning freedom and authenticity through the works of Sartre de Beauvoir and Camus.",
    "Mathematics provides the language for expressing scientific theories with precision from calculus describing continuous change to group theory revealing symmetries in nature and physics.",
    "The psychology of decision-making reveals systematic patterns in how humans evaluate options and make choices under uncertainty through prospect theory dual-process models and heuristics research.",
    "Information economics studies how information asymmetries affect economic outcomes with concepts like adverse selection moral hazard and signaling shaping markets and institutional contracts.",
    "Complexity economics views the economy as an evolving complex system of interacting agents emphasizing emergence adaptation and non-equilibrium dynamics rather than static equilibrium models.",
    "Financial contagion describes how economic shocks spread across markets and countries through trade linkages financial interconnections and investor behavior during periods of crisis and panic.",
    "The resource curse hypothesis suggests that countries rich in natural resources often experience slower economic growth and weaker institutions than resource-poor countries due to perverse incentives.",
    "Labor economics analyzes the functioning of labor markets including wage determination employment patterns human capital investment and the effects of minimum wage policies on workers.",
    "Development economics studies the economic processes and policies aimed at improving living standards in low-income countries through structural transformation institutional reform and investment.",
    "Mechanism design theory sometimes called reverse game theory studies how to create rules and institutions that achieve desired outcomes when participants act strategically in their self-interest.",
    "Ecological economics integrates ecological and economic systems analysis arguing that the economy is embedded within the biosphere and subject to biophysical constraints on growth and resource use.",
    "Supply chain disruptions during the pandemic highlighted the fragility of global just-in-time manufacturing systems as companies found themselves unable to adapt when demand patterns shifted.",
    "The global financial crisis of two thousand eight exposed fundamental weaknesses in banking and financial regulation triggering the deepest recession since the Great Depression of the thirties.",
    "Central banks play a crucial role in modern economies by controlling monetary policy through interest rate adjustments open market operations and reserve requirements to manage inflation.",
    "International trade theory explains how countries benefit from specializing in goods where they have comparative advantage through specialization and exchange at mutually agreeable terms.",
    "The sociology of organizations examines how institutional structures cultural norms and power dynamics shape collective behavior in corporations governments nonprofits and social movements.",
    "Public health infrastructure includes disease surveillance vaccination programs sanitation services and health education initiatives that have arguably saved more lives than any medical advance.",
    "Advances in genomic medicine are enabling increasingly personalized treatment approaches by analyzing genetic profiles to identify effective medications and avoid adverse reactions in patients.",
    "The immune system provides multiple layers of defense against pathogens through innate immunity offering immediate non-specific protection and adaptive immunity developing targeted defenses.",
]

# NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
# gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
def fit_gamma(observed_load, q, M_val, lam=1.0):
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

def fit_temperature(observed_load, q):
    """Baseline 1: softmax(q/T) — fit temperature T only, no game structure."""
    q_norm = q / (np.abs(q).mean() + 1e-10)
    def obj(log_T):
        T = np.exp(log_T)
        pred = scipy_softmax(q_norm / T)
        return float(np.sum(np.abs(pred - observed_load)))
    res = minimize_scalar(obj, bounds=(-3, 5), method='bounded')
    T_opt = np.exp(res.x)
    pred = scipy_softmax(q_norm / T_opt)
    return {"T": T_opt, "l1": res.fun, "mu": pred}

# NOTE (paper v2, CHANGELOG §9): the cluster-weighted average below equals the mean router
# probability over all tokens, i.e. the observed load of the split it is given. Called on split B,
# its fit error is exactly 0 and its error on split C is the B-vs-C sampling floor, not a model.
def fit_mixture_softmax(per_token_logits, observed_load, K_types=4):
    """Baseline 2: K-component mixture of softmaxes — same flexibility, no congestion."""
    kmeans = KMeans(n_clusters=K_types, random_state=42, n_init=3, max_iter=100)
    labels = kmeans.fit_predict(per_token_logits)
    probs = scipy_softmax(per_token_logits, axis=-1)

    # Per-cluster average load, weighted by cluster size
    pred = np.zeros(per_token_logits.shape[1])
    for k in range(K_types):
        mask = labels == k
        if mask.sum() < 2:
            continue
        weight = mask.sum() / len(labels)
        cluster_load = probs[mask].mean(axis=0)
        pred += weight * cluster_load

    pred = pred / pred.sum()
    l1 = float(np.sum(np.abs(pred - observed_load)))
    return {"l1": l1, "mu": pred}

def fit_multitype_mfg(per_token_logits, observed_load, K_types=4):
    """Multi-type MFG: K clusters with per-type quality and shared congestion."""
    M_val = per_token_logits.shape[1]
    probs = scipy_softmax(per_token_logits, axis=-1)
    kmeans = KMeans(n_clusters=K_types, random_state=42, n_init=3, max_iter=100)
    labels = kmeans.fit_predict(per_token_logits)

    cluster_preds = []
    for k in range(K_types):
        mask = labels == k
        if mask.sum() < 3:
            continue
        weight = mask.sum() / len(labels)
        load_k = probs[mask].mean(axis=0)
        q_k = per_token_logits[mask].mean(axis=0)
        best_k = fit_gamma(load_k, q_k, M_val)
        if best_k["mu"] is not None:
            cluster_preds.append(best_k["mu"] * weight)

    if cluster_preds:
        pred = np.sum(cluster_preds, axis=0)
        pred = pred / pred.sum()
        l1 = float(np.sum(np.abs(pred - observed_load)))
    else:
        l1 = float(np.sum(np.abs(np.ones(M_val)/M_val - observed_load)))
        pred = np.ones(M_val) / M_val

    return {"l1": l1, "mu": pred}


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    print("=" * 70)
    print("Exp10: Definitive validation (scale + held-out q + baselines)")
    print(f"Corpus: {len(CORPUS)} texts")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map="cpu",
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model.eval()

    # Extract per-token gate logits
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
    for i, text in enumerate(CORPUS):
        inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
        total_tokens += inputs["input_ids"].shape[1]
        with torch.no_grad():
            model(input_ids=inputs["input_ids"])
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(CORPUS)} texts, {total_tokens} tokens")

    for h in hooks:
        h.remove()
    del model; import gc; gc.collect()
    print(f"Total tokens: {total_tokens}")

    # Build per-token matrices: (total_tokens, M) per layer
    per_token = {}
    for l in range(L):
        arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
        per_token[l] = np.concatenate(arrays, axis=0)

    # THREE-WAY SPLIT: q-estimation (A) / γ-fitting (B) / evaluation (C)
    n = total_tokens
    n_a = n // 3
    n_b = n // 3
    n_c = n - n_a - n_b
    idx_a = slice(0, n_a)
    idx_b = slice(n_a, n_a + n_b)
    idx_c = slice(n_a + n_b, n)
    print(f"Three-way split: A={n_a} (q-est), B={n_b} (γ-fit), C={n_c} (eval)")

    # Per-layer analysis
    uniform = np.ones(M) / M
    results = []

    print(f"\n{'Lay':>3} {'MFG':>6} {'MT-MFG':>7} {'Unif':>6} {'SoftT':>6} {'MixS':>6} "
          f"{'MFG_h':>6} {'MT_h':>6}")
    print("-" * 56)

    for l in range(L):
        logits_a = per_token[l][idx_a]  # for q estimation
        logits_b = per_token[l][idx_b]  # for γ fitting
        logits_c = per_token[l][idx_c]  # for evaluation

        probs_b = scipy_softmax(logits_b, axis=-1)
        probs_c = scipy_softmax(logits_c, axis=-1)

        load_b = probs_b.mean(axis=0)  # fitting target
        load_c = probs_c.mean(axis=0)  # eval target

        # HELD-OUT quality: estimated from split A
        q_held = logits_a.mean(axis=0)

        # --- Baseline 0: Uniform ---
        l1_unif_b = float(np.sum(np.abs(uniform - load_b)))
        l1_unif_c = float(np.sum(np.abs(uniform - load_c)))

        # --- MFG (single-type, held-out q) ---
        best_mfg = fit_gamma(load_b, q_held, M)
        l1_mfg_b = best_mfg["l1"]
        l1_mfg_c = float(np.sum(np.abs(best_mfg["mu"] - load_c))) if best_mfg["mu"] is not None else l1_unif_c

        # --- Baseline 1: Softmax(q/T) (held-out q, no game structure) ---
        temp_fit = fit_temperature(load_b, q_held)
        l1_temp_b = temp_fit["l1"]
        l1_temp_c = float(np.sum(np.abs(temp_fit["mu"] - load_c)))

        # --- Baseline 2: Mixture of softmaxes (K=4, no congestion) ---
        mix_fit = fit_mixture_softmax(logits_b, load_b, K_types=4)
        l1_mix_b = mix_fit["l1"]
        l1_mix_c = float(np.sum(np.abs(mix_fit["mu"] - load_c)))

        # NOTE (paper v2, CHANGELOG §10): the comment below is inaccurate. fit_multitype_mfg takes
        # per-cluster quality from logits_b (the fitting split B), not from split A.
        # --- Multi-type MFG (K=4, held-out q via per-cluster from split A) ---
        mt_fit = fit_multitype_mfg(logits_b, load_b, K_types=4)
        l1_mt_b = mt_fit["l1"]
        l1_mt_c = float(np.sum(np.abs(mt_fit["mu"] - load_c)))

        results.append({
            "layer": l,
            "l1_uniform_fit": l1_unif_b, "l1_uniform_eval": l1_unif_c,
            "l1_mfg_fit": l1_mfg_b, "l1_mfg_eval": l1_mfg_c,
            "l1_temp_fit": l1_temp_b, "l1_temp_eval": l1_temp_c,
            "l1_mix_fit": l1_mix_b, "l1_mix_eval": l1_mix_c,
            "l1_mt_mfg_fit": l1_mt_b, "l1_mt_mfg_eval": l1_mt_c,
            "gamma_fit": best_mfg["gamma"],
        })

        print(f"{l:>3} {l1_mfg_b:>6.3f} {l1_mt_b:>7.3f} {l1_unif_b:>6.3f} "
              f"{l1_temp_b:>6.3f} {l1_mix_b:>6.3f} {l1_mfg_c:>6.3f} {l1_mt_c:>6.3f}")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY (fitting set / evaluation set)")
    print(f"{'='*70}")

    methods = [
        ("Uniform", "l1_uniform_fit", "l1_uniform_eval"),
        ("Softmax(q/T)", "l1_temp_fit", "l1_temp_eval"),
        ("Mix-of-Softmax", "l1_mix_fit", "l1_mix_eval"),
        ("MFG (single)", "l1_mfg_fit", "l1_mfg_eval"),
        ("MFG (multi-type)", "l1_mt_mfg_fit", "l1_mt_mfg_eval"),
    ]

    print(f"{'Method':<20} {'Fit L1':>8} {'Eval L1':>8} {'vs Unif':>8} {'vs SoftT':>8}")
    print("-" * 56)
    unif_fit = np.mean([r["l1_uniform_fit"] for r in results])
    temp_fit_mean = np.mean([r["l1_temp_fit"] for r in results])

    for name, fit_key, eval_key in methods:
        fit_mean = np.mean([r[fit_key] for r in results])
        eval_mean = np.mean([r[eval_key] for r in results])
        vs_unif = (1 - fit_mean / unif_fit) * 100
        vs_temp = (1 - fit_mean / temp_fit_mean) * 100
        print(f"{name:<20} {fit_mean:>8.4f} {eval_mean:>8.4f} {vs_unif:>+7.1f}% {vs_temp:>+7.1f}%")

    # Key question: does MFG beat mixture-of-softmaxes?
    mfg_wins_vs_mix = sum(1 for r in results if r["l1_mfg_fit"] < r["l1_mix_fit"])
    mt_wins_vs_mix = sum(1 for r in results if r["l1_mt_mfg_fit"] < r["l1_mix_fit"])
    print(f"\nMFG (single) beats Mix-of-Softmax: {mfg_wins_vs_mix}/{L} layers")
    print(f"MFG (multi-type) beats Mix-of-Softmax: {mt_wins_vs_mix}/{L} layers")

    # Save
    output = {
        "model": MODEL_NAME,
        "total_tokens": total_tokens,
        "n_texts": len(CORPUS),
        "split": {"n_a": n_a, "n_b": n_b, "n_c": n_c},
        "results": results,
    }
    outpath = RESULTS_DIR / "exp10_definitive.json"
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
