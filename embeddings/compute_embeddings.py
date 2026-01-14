"""Embeddings Module for Topological Void Scouting.

Computes embeddings for papers using Gemini API or other providers.
This file was adapted from Pre-Processing/chi_bridge/embeddings_bridge.py
for use in TDA analysis.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from threading import Lock

import numpy as np

# Rate limiting
_GEMINI_LOCK = Lock()


def _normalize_task_type(task_type: str) -> str:
    if not task_type:
        return "retrieval_document"
    normalized = task_type.strip().lower()
    mapping = {
        "semantic_similarity": "semantic_similarity",
        "semantic-similarity": "semantic_similarity",
        "semanticsimilarity": "semantic_similarity",
        "retrieval_document": "retrieval_document",
        "retrieval-document": "retrieval_document",
        "retrieval_query": "retrieval_query",
        "retrieval-query": "retrieval_query",
        "classification": "classification",
        "clustering": "clustering",
    }
    return mapping.get(normalized, normalized)


def get_gemini_client():
    """Get configured Gemini client."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set in environment")
    
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError("google-generativeai required. Install with: pip install google-generativeai")
    
    with _GEMINI_LOCK:
        genai.configure(api_key=api_key)
    
    return genai


def normalize_vector(vector: List[float]) -> List[float]:
    """L2 normalize a vector."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm > 0:
        return [x / norm for x in vector]
    return vector


def embed_text_gemini(
    text: str,
    model_name: str = "models/embedding-001",
    task_type: str = "retrieval_document",
) -> List[float]:
    """Embed a single text using Gemini API."""
    genai = get_gemini_client()
    
    response = genai.embed_content(
        model=model_name,
        content=text,
        task_type=_normalize_task_type(task_type),
    )
    
    embedding = response.get("embedding")
    if not isinstance(embedding, list):
        raise ValueError("Gemini embedding response missing 'embedding' field")
    
    return normalize_vector([float(x) for x in embedding])


def embed_texts_batch_gemini(
    texts: List[str],
    model_name: str = "models/embedding-001",
    task_type: str = "retrieval_document",
    batch_size: int = 32,
    max_retries: int = 5,
    initial_delay: float = 1.0,
) -> List[List[float]]:
    """Embed multiple texts with batching and rate limit handling."""
    import time
    
    embeddings = []
    total = len(texts)
    
    print(f"  Starting embedding for {total} texts...", flush=True)
    
    for i, text in enumerate(texts):
        retries = 0
        delay = initial_delay
        
        while retries < max_retries:
            try:
                emb = embed_text_gemini(text, model_name, task_type)
                embeddings.append(emb)
                break
            except Exception as e:
                error_str = str(e)
                
                # Check for rate limit error
                if "quota" in error_str.lower() or "429" in error_str:
                    retries += 1
                    if retries < max_retries:
                        print(f"[RATE LIMIT] Waiting {delay:.1f}s before retry {retries}/{max_retries}", flush=True)
                        time.sleep(delay)
                        delay *= 2  # Exponential backoff
                        continue
                
                # Other error - log safely and use zero vector
                try:
                    safe_text = text[:50].encode('ascii', 'replace').decode('ascii')
                    print(f"[WARN] Embedding failed for: {safe_text}... Error: {type(e).__name__}", flush=True)
                except:
                    print(f"[WARN] Embedding failed. Error: {type(e).__name__}", flush=True)
                
                embeddings.append([0.0] * 768)
                break
        else:
            # Max retries exceeded
            print(f"[ERROR] Max retries exceeded, using zero vector", flush=True)
            embeddings.append([0.0] * 768)
        
        # Progress every 10 items
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  Embedded {i + 1}/{total} texts", flush=True)
    
    return embeddings


def paper_to_embedding_text(paper: Dict[str, Any]) -> str:
    """Convert paper to text for embedding.
    
    For TDA, we use abstract (reconstructed from abstract_inverted_index)
    as the primary semantic signal. See report section 2.2.
    """
    parts = []
    
    title = paper.get("title", "")
    if title:
        parts.append(f"Title: {title}")
    
    abstract = paper.get("abstract", "")
    if abstract:
        parts.append(f"Abstract: {abstract}")
    
    # Keywords/topics if available
    topics = paper.get("topics") or []
    if topics:
        topic_str = ", ".join(topics[:10])  # Limit to first 10
        parts.append(f"Topics: {topic_str}")
    else:
        concepts = paper.get("concepts") or []
        if concepts:
            concept_str = ", ".join(concepts[:10])  # Limit to first 10
            parts.append(f"Concepts: {concept_str}")
    
    return "\n".join(parts)


def compute_paper_embeddings(
    papers: List[Dict[str, Any]],
    model_name: str = "models/embedding-001",
    task_type: str = "retrieval_document",
    batch_size: int = 32,
    max_retries: int = 5,
    initial_delay: float = 1.0,
) -> np.ndarray:
    """Compute embeddings for all papers.
    
    Returns:
        np.ndarray of shape [N, D] where N is number of papers and D is embedding dimension.
    """
    texts = [paper_to_embedding_text(p) for p in papers]
    embeddings = embed_texts_batch_gemini(
        texts,
        model_name=model_name,
        task_type=task_type,
        batch_size=batch_size,
        max_retries=max_retries,
        initial_delay=initial_delay,
    )
    return np.array(embeddings, dtype=np.float32)


def save_embeddings(embeddings: np.ndarray, path: Path) -> None:
    """Save embeddings to .npy file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings)


def load_embeddings(path: Path) -> np.ndarray:
    """Load embeddings from .npy file."""
    return np.load(path)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix between two embedding matrices.
    
    Args:
        a: [N, D] normalized embeddings
        b: [M, D] normalized embeddings
    
    Returns:
        [N, M] similarity matrix
    
    For TDA, this is used in Step 2.1: Semantic Similarity Network.
    Similarity S_ij is converted to distance D_ij = 1 - S_ij for Vietoris-Rips complex.
    """
    # Vectors should already be normalized, but ensure it
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def similarity_to_distance_matrix(similarity_matrix: np.ndarray) -> np.ndarray:
    """Convert similarity matrix to distance matrix.
    
    Args:
        similarity_matrix: [N, N] cosine similarity matrix
    
    Returns:
        [N, N] distance matrix where D_ij = 1 - S_ij
    
    This is required for Vietoris-Rips complex construction (Step 2.3).
    """
    # Clamp similarity to [0, 1] range and convert to distance
    similarity_clamped = np.clip(similarity_matrix, 0, 1)
    distance_matrix = 1.0 - similarity_clamped
    # Ensure diagonal is zero
    np.fill_diagonal(distance_matrix, 0.0)
    return distance_matrix


if __name__ == "__main__":
    print("Embeddings module loaded successfully")
    print("Requires GEMINI_API_KEY environment variable")






