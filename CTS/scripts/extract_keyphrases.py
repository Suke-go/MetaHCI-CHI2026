"""
Extract Keyphrases from CHI Corpus.

Uses YAKE (Yet Another Keyword Extractor) to identify multi-word
"concept" terms from paper abstracts.
"""

import json
import logging
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False
    logger.warning("YAKE not installed. Using fallback noun-like heuristic.")

def extract_with_yake(text: str, max_ngram_size: int = 3, num_keywords: int = 20):
    """Extract keyphrases using YAKE."""
    kw_extractor = yake.KeywordExtractor(
        lan="en",
        n=max_ngram_size,
        dedupLim=0.9,
        dedupFunc='seqm',
        windowsSize=1,
        top=num_keywords,
        features=None
    )
    keywords = kw_extractor.extract_keywords(text)
    # Returns list of (keyphrase, score) - lower score is better
    return [kw for kw, score in keywords]

def extract_with_heuristic(text: str, top_n: int = 20):
    """
    Fallback: Extract noun-like terms using simple suffix heuristics.
    Looks for 2-3 word sequences ending in common noun suffixes.
    """
    words = text.lower().split()
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
    trigrams = [f"{words[i]}_{words[i+1]}_{words[i+2]}" for i in range(len(words)-2)]
    
    # Keep those that look "noun-like" (end in noun suffixes)
    noun_suffixes = ("tion", "ment", "ness", "ity", "ance", "ence", "er", "or", "ist", "ing", "ty", "cy", "ism")
    
    candidates = []
    for phrase in bigrams + trigrams:
        parts = phrase.split("_")
        if any(parts[-1].endswith(s) for s in noun_suffixes):
            candidates.append(phrase)
    
    # Count and return top
    counts = Counter(candidates)
    return [kw for kw, _ in counts.most_common(top_n)]

def extract_keyphrases_from_corpus(corpus_path: Path, output_path: Path, year: int):
    """Extract keyphrases from a year's corpus."""
    all_text = []
    paper_count = 0
    
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                paper = json.loads(line)
                text = paper.get("title", "") + " " + paper.get("abstract", "")
                all_text.append(text)
                paper_count += 1
            except:
                continue
    
    logger.info(f"Loaded {paper_count} papers from {year}")
    
    # Aggregate all text for global extraction
    combined_text = " ".join(all_text)
    
    if YAKE_AVAILABLE:
        keyphrases = extract_with_yake(combined_text, num_keywords=100)
    else:
        keyphrases = extract_with_heuristic(combined_text, top_n=100)
    
    # Per-paper extraction for grounding
    paper_keyphrase_map = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                paper = json.loads(line)
                text = (paper.get("title", "") + " " + paper.get("abstract", "")).lower()
                
                # Check which global keyphrases appear in this paper
                matches = [kp for kp in keyphrases if kp.lower().replace("_", " ") in text]
                if matches:
                    paper_keyphrase_map[paper.get("title", "Unknown")] = matches[:5]
            except:
                continue
    
    # Output
    result = {
        "year": year,
        "top_keyphrases": keyphrases[:50],
        "paper_grounding_sample": dict(list(paper_keyphrase_map.items())[:20])
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    print(f"\n--- TOP 20 KEYPHRASES ({year}) ---")
    for i, kp in enumerate(keyphrases[:20]):
        print(f"{i+1}. {kp}")
    
    return keyphrases

if __name__ == "__main__":
    corpus_path = Path("data/raw/by_year/2024.jsonl")
    output_path = Path("results/keyphrases_2024.json")
    
    if corpus_path.exists():
        extract_keyphrases_from_corpus(corpus_path, output_path, 2024)
    else:
        print(f"Corpus not found: {corpus_path}")
