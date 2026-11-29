"""Exp10b: Per-cluster independent softmax baseline vs multi-type MFG.

Reviewer question: does the multi-type MFG improvement come from the game
structure (shared congestion) or just from clustering?

Computes on the same 119-text, three-way split setup as exp10:
  1. Per-cluster independent softmax: softmax(q^{(k)}/T_k) per cluster, no congestion
  2. Multi-type MFG with shared γ: coupled equilibrium (Theorem 3.3)
  3. Existing independent per-cluster MFG: per-cluster γ fitting (exp10 baseline)

Comparison: if (2) >> (1), game structure helps. If (2) ≈ (1), clustering alone explains it.
"""

import json
import time
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax as scipy_softmax
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RESULTS_DIR = Path(__file__).parent.parent / "results"
MODEL_NAME = "allenai/OLMoE-1B-7B-0924"
M = 64; K_ROUTE = 8; L = 16

# Same corpus as exp10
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


def fit_temperature(observed_load, q):
    """Fit softmax(q/T) — no game structure."""
    # NOTE (paper v2, CHANGELOG): dividing q by mean|q| makes the fitted gamma depend on a common shift of the
    # gate logits (which routing ignores) and on their scale. Superseded by experiments/exp13_invariant_refit.py.
    q_norm = q / (np.abs(q).mean() + 1e-10)
    def obj(log_T):
        T = np.exp(log_T)
        pred = scipy_softmax(q_norm / T)
        return float(np.sum(np.abs(pred - observed_load)))
    res = minimize_scalar(obj, bounds=(-3, 5), method='bounded')
    T_opt = np.exp(res.x)
    pred = scipy_softmax(q_norm / T_opt)
    return {"T": T_opt, "l1": res.fun, "mu": pred}


def fit_gamma_simple(observed_load, q, M_val, lam=1.0):
    """Fit single-type MFG: solve mu* ∝ exp((q-γμ*)/λ) via iteration."""
    q_norm = q / (np.abs(q).mean() + 1e-10)
    best_g, best_l1, best_mu = 0, np.inf, None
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
            best_g, best_l1, best_mu = g, l1, mu.copy()
    return {"gamma": best_g, "l1": best_l1, "mu": best_mu}


def per_cluster_softmax(logits_cluster, load_cluster, q_cluster, weight):
    """Per-cluster independent softmax: softmax(q^{(k)}/T_k), fit T_k."""
    fit = fit_temperature(load_cluster, q_cluster)
    return fit["mu"], fit["l1"]


def multitype_mfg_coupled(cluster_qs, cluster_loads, cluster_weights, overall_load,
                           M_val=64, lam=1.0):
    """True multi-type MFG with shared congestion (Theorem 3.3).

    Solve: μ_i^{(k)} ∝ exp((q_i^{(k)} - γ·f_i) / λ) for each k
    where f_i = Σ_k w_k μ_i^{(k)} is the shared aggregate load.
    Fit single γ globally.
    """
    K = len(cluster_qs)
    best_g, best_l1, best_mus, best_f = 0, np.inf, None, None

    for g in np.logspace(-2, 2.5, 60):
        # Initialize per-type distributions uniformly
        mus = [np.ones(M_val) / M_val for _ in range(K)]

        for iteration in range(500):
            # Compute shared aggregate load
            f = np.zeros(M_val)
            for k in range(K):
                f += cluster_weights[k] * mus[k]

            # Update each type's distribution
            max_change = 0.0
            for k in range(K):
                q_norm = cluster_qs[k] / (np.abs(cluster_qs[k]).mean() + 1e-10)
                logits = (q_norm - g * f) / lam
                mu_new = scipy_softmax(logits)
                max_change = max(max_change, np.sum(np.abs(mu_new - mus[k])))
                mus[k] = 0.3 * mu_new + 0.7 * mus[k]

            if max_change < 1e-8:
                break

        # Compute predicted aggregate load
        f_pred = np.zeros(M_val)
        for k in range(K):
            f_pred += cluster_weights[k] * mus[k]
        f_pred = f_pred / f_pred.sum()

        l1 = float(np.sum(np.abs(f_pred - overall_load)))
        if l1 < best_l1:
            best_g, best_l1 = g, l1
            best_mus = [mu.copy() for mu in mus]
            best_f = f_pred.copy()

    return {"gamma": best_g, "l1": best_l1, "mus": best_mus, "f": best_f}


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    K_TYPES = 4

    print("=" * 70)
    print("Exp10b: Per-cluster softmax baseline vs multi-type MFG")
    print(f"Corpus: {len(CORPUS)} texts, K_types={K_TYPES}")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="cpu",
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
    del model
    import gc; gc.collect()
    print(f"Total tokens: {total_tokens}")

    # Build per-token matrices
    per_token = {}
    for l in range(L):
        arrays = [cap[0] if len(cap.shape) == 3 else cap for cap in gate_logits[l]]
        per_token[l] = np.concatenate(arrays, axis=0)

    # Three-way split (same as exp10)
    n = total_tokens
    n_a = n // 3
    n_b = n // 3
    n_c = n - n_a - n_b
    idx_a = slice(0, n_a)
    idx_b = slice(n_a, n_a + n_b)
    idx_c = slice(n_a + n_b, n)
    print(f"Split: A={n_a}, B={n_b}, C={n_c}")

    results = []
    print(f"\n{'Lay':>3} {'Indep-Soft':>11} {'Indep-MFG':>10} {'MT-MFG':>8} {'MFG':>6} {'Unif':>6}")
    print("-" * 56)

    for l in range(L):
        logits_a = per_token[l][idx_a]
        logits_b = per_token[l][idx_b]
        logits_c = per_token[l][idx_c]

        probs_b = scipy_softmax(logits_b, axis=-1)
        probs_c = scipy_softmax(logits_c, axis=-1)
        load_b = probs_b.mean(axis=0)
        load_c = probs_c.mean(axis=0)

        # Held-out quality from set A
        q_held = logits_a.mean(axis=0)

        # Single-type baselines
        l1_unif = float(np.sum(np.abs(np.ones(M) / M - load_c)))
        mfg_fit = fit_gamma_simple(load_b, q_held, M)
        l1_mfg = float(np.sum(np.abs(mfg_fit["mu"] - load_c)))

        # Cluster tokens on set B
        kmeans = KMeans(n_clusters=K_TYPES, random_state=42, n_init=3, max_iter=100)
        labels_b = kmeans.fit_predict(logits_b)
        # Assign set A and C tokens to nearest cluster
        labels_a = kmeans.predict(logits_a)
        labels_c = kmeans.predict(logits_c)

        # Per-cluster data
        cluster_qs = []      # quality from set A
        cluster_loads = []   # load from set B (fitting target)
        cluster_weights = [] # from set B
        cluster_loads_c = [] # load from set C (eval)
        cluster_weights_c = []

        for k in range(K_TYPES):
            mask_a = labels_a == k
            mask_b = labels_b == k
            mask_c = labels_c == k
            if mask_b.sum() < 3 or mask_a.sum() < 3:
                continue
            w_b = mask_b.sum() / len(labels_b)
            w_c = mask_c.sum() / len(labels_c)
            cluster_qs.append(logits_a[mask_a].mean(axis=0))
            cluster_loads.append(probs_b[mask_b].mean(axis=0))
            cluster_weights.append(w_b)
            cluster_loads_c.append(probs_c[mask_c].mean(axis=0))
            cluster_weights_c.append(w_c)

        K_used = len(cluster_qs)

        # === Baseline 1: Per-cluster independent softmax ===
        indep_soft_pred = np.zeros(M)
        for k in range(K_used):
            q_k_norm = cluster_qs[k] / (np.abs(cluster_qs[k]).mean() + 1e-10)
            fit_k = fit_temperature(cluster_loads[k], cluster_qs[k])
            indep_soft_pred += cluster_weights[k] * fit_k["mu"]
        indep_soft_pred /= indep_soft_pred.sum()
        l1_indep_soft = float(np.sum(np.abs(indep_soft_pred - load_c)))

        # === Baseline 2: Per-cluster independent MFG (exp10's approach) ===
        indep_mfg_pred = np.zeros(M)
        for k in range(K_used):
            fit_k = fit_gamma_simple(cluster_loads[k], cluster_qs[k], M)
            indep_mfg_pred += cluster_weights[k] * fit_k["mu"]
        indep_mfg_pred /= indep_mfg_pred.sum()
        l1_indep_mfg = float(np.sum(np.abs(indep_mfg_pred - load_c)))

        # === Multi-type MFG with shared congestion ===
        mt_fit = multitype_mfg_coupled(cluster_qs, cluster_loads, cluster_weights, load_b, M)
        # Evaluate on set C
        mt_pred_c = np.zeros(M)
        for k in range(K_used):
            mt_pred_c += cluster_weights_c[k] * mt_fit["mus"][k] if k < len(mt_fit["mus"]) else 0
        if mt_pred_c.sum() > 0:
            mt_pred_c /= mt_pred_c.sum()
        l1_mt_mfg = float(np.sum(np.abs(mt_pred_c - load_c)))

        results.append({
            "layer": l,
            "l1_uniform": l1_unif,
            "l1_mfg": l1_mfg,
            "l1_indep_softmax": l1_indep_soft,
            "l1_indep_mfg": l1_indep_mfg,
            "l1_mt_mfg_coupled": l1_mt_mfg,
            "mt_gamma": mt_fit["gamma"],
            "n_clusters": K_used,
        })

        print(f"{l:>3} {l1_indep_soft:>11.4f} {l1_indep_mfg:>10.4f} "
              f"{l1_mt_mfg:>8.4f} {l1_mfg:>6.3f} {l1_unif:>6.3f}")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY (held-out set C)")
    print(f"{'='*70}")

    methods = [
        ("Uniform", "l1_uniform"),
        ("Single MFG", "l1_mfg"),
        ("Indep softmax/cluster", "l1_indep_softmax"),
        ("Indep MFG/cluster", "l1_indep_mfg"),
        ("MT-MFG (shared γ)", "l1_mt_mfg_coupled"),
    ]

    for name, key in methods:
        vals = [r[key] for r in results]
        print(f"  {name:<25} mean L1 = {np.mean(vals):.4f}")

    # Key comparison
    indep = np.mean([r["l1_indep_softmax"] for r in results])
    coupled = np.mean([r["l1_mt_mfg_coupled"] for r in results])
    indep_mfg = np.mean([r["l1_indep_mfg"] for r in results])
    diff = (indep - coupled) / indep * 100
    print(f"\n  Coupled MT-MFG vs Indep softmax: {diff:+.1f}% {'(game helps)' if diff > 0 else '(clustering alone suffices)'}")

    mt_wins = sum(1 for r in results if r["l1_mt_mfg_coupled"] < r["l1_indep_softmax"])
    print(f"  MT-MFG beats Indep softmax: {mt_wins}/{L} layers")

    # Save
    outpath = RESULTS_DIR / "exp10b_cluster_baselines.json"
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved to {outpath}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
