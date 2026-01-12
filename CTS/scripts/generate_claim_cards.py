"""
Generate Auditable Claim Cards for CHI 2026.

This is the core pipeline for Route C: Auditable Atlas.
It produces claim cards with:
1. Concept-level generators (not verbs)
2. Witness papers for each edge
3. Bootstrap stability
4. Matched-null significance
"""

import json
import logging
import random
import numpy as np
import networkx as nx
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import gudhi

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

# --- CONCEPT HYGIENE ---

# Canonical forms for synonyms
CANONICAL_MAP = {
    # LLM / AI variants
    "large language models": "llm",
    "language models": "llm",
    "llms": "llm",
    "large language model": "llm",
    "generative ai": "generative_ai",
    "generative artificial intelligence": "generative_ai",
    "chatgpt": "llm_chatbot",
    "gpt-4": "llm_chatbot",
    "gpt": "llm_chatbot",
    "conversational agent": "conversational_agent",
    "conversational agents": "conversational_agent",
    "chatbot": "chatbot",
    "chatbots": "chatbot",
    "voice assistant": "voice_assistant",
    "voice assistants": "voice_assistant",
    "virtual assistant": "virtual_assistant",
    "virtual assistants": "virtual_assistant",
    "smart speaker": "smart_speaker",
    "smart speakers": "smart_speaker",
    
    # XR / Immersive
    "virtual reality": "vr",
    "virtual reality experiences": "vr",
    "vr environment": "vr",
    "vr environments": "vr",
    "augmented reality": "ar",
    "augmented reality applications": "ar",
    "mixed reality": "mr",
    "extended reality": "xr",
    "social virtual reality": "social_vr",
    "social vr": "social_vr",
    "head-mounted display": "hmd",
    "head-mounted displays": "hmd",
    "head mounted display": "hmd",
    "hmd": "hmd",
    "360-degree video": "360_video",
    "360 video": "360_video",
    
    # UX/UI
    "user experience": "ux",
    "user experience design": "ux_design",
    "user interface design": "ui_design",
    "user interface": "ui",
    "user interfaces": "ui",
    "human-computer interaction": "hci",
    "human computer interaction": "hci",
    
    # ML / AI
    "machine learning": "ml",
    "deep learning": "deep_learning",
    "artificial intelligence": "ai",
    "neural network": "neural_network",
    "neural networks": "neural_network",
    "deep neural network": "neural_network",
    "reinforcement learning": "rl",
    "natural language processing": "nlp",
    "computer vision": "cv",
    
    # Accessibility
    "screen reader": "screen_reader",
    "screen readers": "screen_reader",
    "assistive technology": "assistive_tech",
    "assistive technologies": "assistive_tech",
    
    # Ubicomp / IoT / Sensing
    "internet of things": "iot",
    "smart home": "smart_home",
    "smart homes": "smart_home",
    "wearable device": "wearable",
    "wearable devices": "wearable",
    "wearable technology": "wearable",
    "wearable technologies": "wearable",
    "smartwatch": "smartwatch",
    "fitness tracker": "fitness_tracker",
    "human activity recognition": "har",
    "activity recognition": "har",
    "inertial-based human activity": "har",
    "sensor-based human activity": "har",
    "inertial-based": "inertial_sensing",
    
    # Social / Platforms
    "social media": "social_media",
    "social network": "social_network",
    "social networks": "social_network",
    "online community": "online_community",
    "online communities": "online_community",
    "content moderation": "content_moderation",
    "misinformation": "misinformation",
    "disinformation": "misinformation",
    "fake news": "misinformation",
    
    # Privacy / Security
    "personal data": "personal_data",
    "data privacy": "data_privacy",
    "privacy concerns": "privacy",
    "privacy concern": "privacy",
    "informed consent": "informed_consent",
    "dark pattern": "dark_pattern",
    "dark patterns": "dark_pattern",
    "deceptive design": "dark_pattern",
    "iot security": "iot_security",
    
    # Health
    "mental health": "mental_health",
    "digital health": "digital_health",
    "mhealth": "mhealth",
    "m-health": "mhealth",
    "mobile health": "mhealth",
    "telehealth": "telehealth",
    "telemedicine": "telehealth",
}

# Generic method phrases and glue words to EXCLUDE from topology layer
# These are methodological/academic terms, not domain concepts
METHOD_PHRASES = {
    # Glue words (High priority exclusion)
    "people", "online", "hci", "human", "humans", "digital",
    "technology", "technologies", "tech", "system", "systems",
    "application", "applications", "app", "apps",
    "user", "users", "participant", "participants",
    "study", "studies", "design", "designs",
    "research", "paper", "concept", "concepts",
    
    # Study/research terms
    "user study", "experiment", "experiments", "evaluation", "evaluations", 
    "interview", "interviews", "survey", "surveys", "observation", "observations",
    "questionnaire", "questionnaires", "focus group", "focus groups",
    "field study", "case study", "pilot study",
    
    # Design/method terms
    "design space", "design process", "design implications", "design fiction",
    "prototype", "prototypes", "prototyping", 
    "interface", "interfaces", "interaction", "interactions",
    "approach", "approaches", "framework", "frameworks",
    "model", "models", "tool", "tools", "technique", "techniques",
    "methodology", "methodologies", "method", "methods",
    "implementation", "implementations", "algorithm", "algorithms",
    
    # Analysis terms  
    "analysis", "analyses", "data", "dataset", "datasets",
    "results", "result", "findings", "finding",
    "implications", "implication", "future work", "future research",
    "discussion", "conclusion", "conclusions", "limitations", "limitation",
    "contribution", "contributions",
    
    # VR/AR specific method/meta terms
    "extended", "mixed", "reality", "environment", "environments",
    "experience", "experiences", "presence", "immersion",
    "virtual", "augmented", "3d", "spatial",
    
    # Generic qualifiers
    "new", "novel", "existing", "previous", "prior",
    "different", "various", "several", "multiple",
    "potential", "possible", "proposed", "present",
    "first", "second", "third", "main", "major", "key",
    
    # Generic actions (verbs converted to nouns)
    "use", "using", "used", "support", "supports", 
    "explore", "explores", "exploring", "exploration",
    "understand", "understanding", "improve", "improving",
    "provide", "provides", "enable", "enables", "enabling",
    "develop", "develops", "developing", "development",
    "create", "creates", "creating", "creation",
    "identify", "identifies", "identifying", "identification",
    "examine", "examines", "examining", "examination",
    "investigate", "investigates", "investigating", "investigation",
    "perform", "performance", "task", "tasks",
    "behavior", "behaviour", "behaviors", "behaviours",
    "context", "contexts", "content", "contents",
    "feature", "features", "function", "functions", "functionality",
    "process", "processes", "activity", "activities",
    "communication", "collaboration", 
    "work", "working", "practice", "practices",
}

def canonicalize(phrase: str) -> str:
    """Convert phrase to canonical form."""
    p = phrase.lower().strip()
    return CANONICAL_MAP.get(p, p.replace(" ", "_"))

def is_domain_concept(phrase: str) -> bool:
    """Check if phrase is a domain concept (not a method phrase)."""
    p = phrase.lower().strip()
    # Check exact match
    if p in METHOD_PHRASES:
        return False
    # Check with spaces instead of underscores (since canonicalize adds underscores)
    if p.replace("_", " ") in METHOD_PHRASES:
        return False
    return True

# --- KEYPHRASE EXTRACTION PER PAPER ---

try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False

def extract_paper_keyphrases(text: str, max_kw: int = 10) -> list:
    """Extract keyphrases from a single paper."""
    if not YAKE_AVAILABLE:
        return []
    
    kw_extractor = yake.KeywordExtractor(
        lan="en", n=3, dedupLim=0.9, top=max_kw
    )
    keywords = kw_extractor.extract_keywords(text)
    
    # Canonicalize and filter
    result = []
    for kw, score in keywords:
        canonical = canonicalize(kw)
        if is_domain_concept(canonical) and len(canonical) > 2:
            result.append(canonical)
    return result

# --- CO-OCCURRENCE GRAPH ---

def build_concept_graph(papers: list) -> nx.Graph:
    """
    Build a concept co-occurrence graph.
    Nodes = concepts, Edges = papers where they co-occur.
    """
    G = nx.Graph()
    edge_papers = defaultdict(list)  # (c1, c2) -> [paper_titles]
    concept_freq = Counter()
    
    for paper in papers:
        text = paper.get("title", "") + " " + paper.get("abstract", "")
        concepts = extract_paper_keyphrases(text)
        
        for c in concepts:
            concept_freq[c] += 1
        
        # Add edges for co-occurring concepts
        for c1, c2 in combinations(set(concepts), 2):
            edge_key = tuple(sorted([c1, c2]))
            edge_papers[edge_key].append(paper.get("title", "Unknown"))
    
    # Filter low-frequency concepts (lowered threshold)
    min_freq = 2  # Was 3
    valid_concepts = {c for c, f in concept_freq.items() if f >= min_freq}
    
    # Build graph with PMI-like weighting
    total_papers = len(papers)
    for (c1, c2), paper_list in edge_papers.items():
        if c1 in valid_concepts and c2 in valid_concepts:
            # Co-occurrence count
            cooc = len(paper_list)
            # PMI approximation (higher = more specific association)
            pmi = np.log2((cooc * total_papers) / (concept_freq[c1] * concept_freq[c2] + 1e-9))
            
            # Lowered threshold: cooc >= 1 (was 2), pmi check relaxed
            if cooc >= 1:  # Allow any co-occurrence
                G.add_edge(c1, c2, weight=max(pmi, 0.1), cooc=cooc, papers=paper_list[:5])
    
    logger.info(f"Built graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G

# --- PERSISTENT HOMOLOGY ON GRAPH ---

def compute_graph_ph(G: nx.Graph) -> list:
    """
    Compute H1 persistence using a weighted graph filtration.
    Lower PMI edges are added later (inverted for filtration).
    """
    if G.number_of_edges() == 0:
        return []
    
    # Invert PMI for filtration (high PMI = early, low PMI = late)
    max_pmi = max(d['weight'] for _, _, d in G.edges(data=True))
    
    # Build distance matrix for Rips
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {node: i for i, node in enumerate(nodes)}
    
    # Create distance matrix (1 - normalized_pmi)
    dist_matrix = np.ones((n, n)) * 2.0  # Default: not connected
    np.fill_diagonal(dist_matrix, 0)
    
    for u, v, d in G.edges(data=True):
        i, j = node_idx[u], node_idx[v]
        # Convert PMI to distance: high PMI = low distance
        dist = 1.0 - (d['weight'] / (max_pmi + 1e-9))
        dist_matrix[i, j] = dist
        dist_matrix[j, i] = dist
    
    # Compute PH
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=2.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    pairs = st.persistence_pairs()
    
    # Extract H1 features
    h1_features = []
    for birth, death in pairs:
        if len(birth) == 2:  # H1 feature
            death_time = st.filtration(death) if len(death) > 0 else 2.0
            birth_time = st.filtration(birth)
            persistence = death_time - birth_time
            
            # Map back to concepts
            u, v = birth
            birth_edge = (nodes[u], nodes[v])
            
            h1_features.append({
                "birth_edge": birth_edge,
                "birth_time": birth_time,
                "persistence": persistence
            })
    
    h1_features.sort(key=lambda x: x["persistence"], reverse=True)
    logger.info(f"PH computed: {len(h1_features)} H1 features found")
    
    if not h1_features:
        return None
    
    return h1_features, G, nodes, node_idx, dist_matrix

# --- GENERATOR EXTRACTION WITH WITNESS PAPERS ---

def extract_generator_with_witnesses(G: nx.Graph, feature: dict, dist_matrix, nodes, node_idx) -> dict:
    """Extract the cycle generator and its witness papers."""
    u, v = feature["birth_edge"]
    
    # Build sublevel graph (edges present before birth)
    sub_G = nx.Graph()
    for n1, n2, d in G.edges(data=True):
        i, j = node_idx[n1], node_idx[n2]
        if dist_matrix[i, j] < feature["birth_time"]:
            sub_G.add_edge(n1, n2, **d)
    
    # Find shortest path (the cycle)
    try:
        path = nx.shortest_path(sub_G, source=u, target=v)
        cycle_concepts = path
        
        # Get witness papers for each edge in the cycle
        witness_papers = []
        for i in range(len(path) - 1):
            c1, c2 = path[i], path[i+1]
            if G.has_edge(c1, c2):
                edge_data = G.get_edge_data(c1, c2)
                witness_papers.extend(edge_data.get("papers", [])[:2])
        
        # Add the closing edge (u, v)
        if G.has_edge(u, v):
            edge_data = G.get_edge_data(u, v)
            witness_papers.extend(edge_data.get("papers", [])[:2])
        
        return {
            "concepts": cycle_concepts,
            "persistence": feature["persistence"],
            "witness_papers": list(set(witness_papers))[:8]
        }
    except nx.NetworkXNoPath:
        return None

# --- BOOTSTRAP STABILITY ---

def compute_generator_stability(papers: list, target_generator: dict, n_bootstrap: int = 20) -> float:
    """Check how often the generator's concepts co-occur under resampling."""
    target_concepts = set(target_generator["concepts"])
    count = 0
    
    for _ in range(n_bootstrap):
        # Resample papers
        sample = random.choices(papers, k=len(papers))
        G = build_concept_graph(sample)
        
        # Check if target concepts form a connected subgraph
        subgraph = G.subgraph([c for c in target_concepts if c in G])
        if subgraph.number_of_nodes() >= 3 and nx.is_connected(subgraph):
            count += 1
    
    return count / n_bootstrap

# --- MATCHED NULL ---

def compute_matched_null_significance(G: nx.Graph, generator: dict, n_perms: int = 30) -> float:
    """
    Test if the generator's structure exceeds a matched null.
    Null: Random subgraphs of the same size.
    """
    target_size = len(generator["concepts"])
    obs_density = len(list(G.subgraph(generator["concepts"]).edges())) / (target_size * (target_size - 1) / 2 + 1e-9)
    
    null_densities = []
    all_nodes = list(G.nodes())
    
    for _ in range(n_perms):
        if len(all_nodes) >= target_size:
            random_nodes = random.sample(all_nodes, target_size)
            subgraph = G.subgraph(random_nodes)
            null_density = len(list(subgraph.edges())) / (target_size * (target_size - 1) / 2 + 1e-9)
            null_densities.append(null_density)
    
    if not null_densities:
        return 1.0
    
    # P-value: proportion of nulls >= observed
    p_value = np.mean(np.array(null_densities) >= obs_density)
    return p_value

# --- MAIN CLAIM CARD GENERATOR ---

def generate_claim_card(corpus_path: Path, cluster_name: str, year: int) -> dict:
    """Generate a complete claim card for a cluster."""
    logger.info(f"Generating claim card for {cluster_name} ({year})")
    
    # Load papers
    papers = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                papers.append(json.loads(line))
            except:
                continue
    
    # Build concept graph
    G = build_concept_graph(papers)
    
    if G.number_of_edges() < 5:
        logger.warning(f"Insufficient edges for {cluster_name}")
        return None
    
    # Compute PH
    result = compute_graph_ph(G)
    if not result or not result[0]:
        return None
    
    h1_features, G, nodes, node_idx, dist_matrix = result
    
    logger.info(f"Found {len(h1_features)} H1 features")
    if h1_features:
        logger.info(f"Top feature: edge={h1_features[0]['birth_edge']}, pers={h1_features[0]['persistence']:.3f}")
    
    # Extract top generator
    top_generator = None
    for i, feat in enumerate(h1_features[:10]):  # Try more features
        gen = extract_generator_with_witnesses(G, feat, dist_matrix, nodes, node_idx)
        logger.info(f"Feature {i}: edge={feat['birth_edge']}, gen={gen}")
        if gen and len(gen["concepts"]) >= 3:
            top_generator = gen
            break
    
    if not top_generator:
        logger.warning(f"No valid generator for {cluster_name}")
        return None
    
    # Stability
    stability = compute_generator_stability(papers, top_generator)
    
    # Matched null
    p_value = compute_matched_null_significance(G, top_generator)
    
    return {
        "cluster": cluster_name,
        "year": year,
        "generator_concepts": top_generator["concepts"],
        "witness_papers": top_generator["witness_papers"],
        "persistence": top_generator["persistence"],
        "stability": stability,
        "matched_null_p": p_value
    }

def print_claim_card(card: dict):
    """Pretty print a claim card."""
    if not card:
        print("No claim card generated.")
        return
    
    print(f"\n{'='*60}")
    print(f"CLAIM CARD: {card['cluster']} ({card['year']})")
    print(f"{'='*60}")
    print(f"Generator Concepts: {' <-> '.join(card['generator_concepts'])}")
    print(f"Persistence: {card['persistence']:.3f}")
    print(f"Stability: {card['stability']:.2f}")
    print(f"Matched-Null p-value: {card['matched_null_p']:.3f}")
    print(f"\nWitness Papers:")
    for p in card['witness_papers'][:5]:
        print(f"  - {p}")

if __name__ == "__main__":
    corpus_path = Path("data/raw/by_year/2024.jsonl")
    
    if not corpus_path.exists():
        print(f"Corpus not found: {corpus_path}")
    else:
        # Generate claim card for full 2024 corpus (as a test)
        card = generate_claim_card(corpus_path, "CHI_2024_Full", 2024)
        print_claim_card(card)
        
        # Save
        if card:
            Path("results/claim_cards").mkdir(parents=True, exist_ok=True)
            with open("results/claim_cards/chi_2024_full.json", "w") as f:
                json.dump(card, f, indent=2)
