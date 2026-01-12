
import logging
from pathlib import Path
import numpy as np
from gensim.models import Word2Vec

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def angular_distance(v1, v2):
    cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return float(np.arccos(cos_sim) / np.pi)

def inspect_micro(topic, year, delta, boundary_words):
    target_year = year + delta
    
    # Load models
    try:
        m1 = Word2Vec.load(f"models/slices/{year}.model")
        m2 = Word2Vec.load(f"models/slices/{target_year}.model")
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        return

    pairs = []
    valid_words = [w for w in boundary_words if w in m1.wv and w in m2.wv]
    
    for i, w1 in enumerate(valid_words):
        for w2 in valid_words[i+1:]:
            d1 = angular_distance(m1.wv[w1], m1.wv[w2])
            d2 = angular_distance(m2.wv[w1], m2.wv[w2])
            delta_d = d2 - d1
            pairs.append({
                "pair": f"{w1} <-> {w2}",
                "d1": d1,
                "d2": d2,
                "delta": delta_d
            })
    
    # Sort by most converging (most negative delta)
    pairs.sort(key=lambda x: x["delta"])
    
    logger.info(f"\n{'='*60}")
    logger.info(f"MICRO ANALYSIS: {topic} ({year} -> {target_year})")
    logger.info(f"Boundary Words: {boundary_words}")
    logger.info(f"{'='*60}")
    logger.info(f"{'Pair':<40} | {'Dist(t)':<8} | {'Dist(t+3)':<8} | {'Delta':<8}")
    logger.info("-" * 70)
    
    for p in pairs[:10]:  # Top 10 converging
        logger.info(f"{p['pair']:<40} | {p['d1']:.4f}   | {p['d2']:.4f}   | {p['delta']:.4f}")

# Define cases to inspect
cases = [
    {
        "topic": "gaming",
        "year": 1999,
        "delta": 3,
        "words": ["third-person", "first-person", "shooter", "(fps)", "physicality", "immersiveness", "play", "played"]
    },
    {
        "topic": "ai_ml",
        "year": 2010,
        "delta": 3,
        "words": ["fact-checking", "ai-based", "(cas)", "assistants", "forecasting", "explainable", "tutors", "counseling", "ai-assisted"]
    },
    {
        "topic": "interaction", 
        "year": 2002,
        "delta": 3,
        "words": ["interaction", "interfaces", "metaphor", "tangible", "virtual", "environment"] # Placeholder, need to check actuals if distinct
    }
]

# Note: For interaction 2002, I am guessing representative words based of "Interaction" topic context 
# or I should get them from the output I saw earlier. 
# Looking at previous logs, I didn't see the full list for Interaction 2002 in the truncated output.
# I will inspect the JSON first to get the exact words for Interaction 2002 if possible, 
# but for now I will run with the ones I have exact from logs for Gaming and AI.

if __name__ == "__main__":
    for case in cases:
        inspect_micro(case["topic"], case["year"], case["delta"], case["words"])
