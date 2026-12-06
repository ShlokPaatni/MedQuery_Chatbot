"""
embed_index.py - Turns text chunks into embeddings and builds the FAISS index.

Can be run from the command line (`python embed_index.py`) or called directly
from app.py when the user clicks "Rebuild index" or uploads a new document.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from chunk import chunk_documents
from ingest import load_documents


def rebuild_index(
    data_dir: Path = config.DATA_DIR,
    index_dir: Path = config.INDEX_DIR,
    model: Optional[SentenceTransformer] = None,
) -> Dict[str, Any]:
    """
    Load all documents from data_dir, chunk them, embed them, normalize vectors,
    and save a FAISS IndexFlatIP (cosine similarity) index to index_dir.
    """
    documents, warnings = load_documents(data_dir)
    if not documents:
        return {
            "success": False,
            "num_documents": 0,
            "num_chunks": 0,
            "warnings": warnings,
            "message": "No readable documents found in data/. Add .txt or .pdf files first.",
        }

    chunks = chunk_documents(documents)
    if not chunks:
        return {
            "success": False,
            "num_documents": len(documents),
            "num_chunks": 0,
            "warnings": warnings,
            "message": "Documents were loaded, but no text chunks could be created.",
        }

    # Reuse the cached model if passed from Streamlit; otherwise load it once
    embedder = model or SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    texts = [str(ch["text"]) for ch in chunks]

    # Encode texts to vectors and L2-normalize so Inner Product == Cosine Similarity
    # Embedding = converting text into a dense numeric vector capturing meaning.
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    # IndexFlatIP = exact Inner Product search; with normalized vectors, score is 0 to 1
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_INDEX_PATH))

    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return {
        "success": True,
        "num_documents": len(documents),
        "num_chunks": len(chunks),
        "warnings": warnings,
        "message": f"Index built successfully: {len(chunks)} chunks from {len(documents)} document(s).",
    }


if __name__ == "__main__":
    print("Building MedQuery FAISS index...")
    result = rebuild_index()
    for w in result["warnings"]:
        print(f"[Warning] {w}")
    print(result["message"])
