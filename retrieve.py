"""
retrieve.py - Searches the FAISS index to find the most relevant text chunks.

Uses normalized embeddings and IndexFlatIP so similarity scores lie cleanly
between 0.0 and 1.0.
"""

import json
from typing import Any, Dict, List, Optional, Tuple
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


class IndexNotBuiltError(FileNotFoundError):
    """Raised when the FAISS index or metadata file does not exist yet."""


def load_embedding_model() -> SentenceTransformer:
    """Load the SentenceTransformer model used for embeddings."""
    return SentenceTransformer(config.EMBEDDING_MODEL_NAME)


def load_index_and_metadata() -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    Load the saved FAISS index and chunk metadata from disk.
    Raises IndexNotBuiltError with a friendly message if missing.
    """
    if not config.FAISS_INDEX_PATH.exists() or not config.METADATA_PATH.exists():
        raise IndexNotBuiltError(
            "Search index is not built yet. Run `python embed_index.py` "
            "or click 'Rebuild Index' in the sidebar."
        )

    index = faiss.read_index(str(config.FAISS_INDEX_PATH))
    with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


def retrieve_chunks(
    query: str,
    top_k: int = config.TOP_K,
    model: Optional[SentenceTransformer] = None,
    index: Optional[faiss.Index] = None,
    metadata: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Embed the user's question and return the top_k matching chunks with
    cosine similarity scores in [0.0, 1.0].
    """
    if not query or not query.strip():
        return []

    embedder = model or load_embedding_model()
    if index is None or metadata is None:
        index, metadata = load_index_and_metadata()

    if index.ntotal == 0 or not metadata:
        return []

    # Encode and normalize the query vector
    query_vec = embedder.encode([query.strip()], normalize_embeddings=True, show_progress_bar=False)
    query_vec = np.asarray(query_vec, dtype="float32")
    faiss.normalize_L2(query_vec)

    k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vec, k)

    results: List[Dict[str, Any]] = []
    for raw_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        # Clamp score to [0.0, 1.0] for a clean confidence display
        score = max(0.0, min(1.0, float(raw_score)))
        chunk_info = metadata[idx]
        results.append({
            "filename": chunk_info["filename"],
            "chunk_id": chunk_info["chunk_id"],
            "text": chunk_info["text"],
            "score": round(score, 4),
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results


if __name__ == "__main__":
    test_query = input("Enter a test medical question: ").strip()
    try:
        matches = retrieve_chunks(test_query)
        if not matches:
            print("No chunks found.")
        for i, m in enumerate(matches, start=1):
            print(f"\n[{i}] File: {m['filename']} | Score: {m['score']:.2f}")
            print(f"    {m['text']}")
    except IndexNotBuiltError as err:
        print(f"Error: {err}")
