"""
chunk.py - Splits documents into small, overlapping chunks.

Improved chunking: prefers splitting at sentence boundaries while keeping
each chunk near CHUNK_SIZE_WORDS (60 words) with CHUNK_OVERLAP_WORDS (15 words).
"""

import re
from typing import Dict, List
import config


def split_into_sentences(text: str) -> List[str]:
    """
    Split cleaned text into sentences at '.', '!', or '?' boundaries.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in sentences if s.strip()]


def _split_long_sentence(sentence: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Fallback splitter when a single sentence is longer than chunk_size words.
    Splits strictly by word count with overlap.
    """
    words = sentence.split()
    step = max(1, chunk_size - overlap)
    pieces: List[str] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size])
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(words):
            break
    return pieces


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
) -> List[str]:
    """
    Split text into chunks of roughly `chunk_size` words, preferring whole
    sentences and carrying over `overlap` trailing words to the next chunk.
    """
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 4)

    sentences = split_into_sentences(text)
    if not sentences:
        return []

    # Break any unusually long sentence into word-sized pieces first
    units: List[str] = []
    for sent in sentences:
        if len(sent.split()) > chunk_size:
            units.extend(_split_long_sentence(sent, chunk_size, overlap))
        else:
            units.append(sent)

    chunks: List[str] = []
    current_sentences: List[str] = []
    current_word_count = 0

    for unit in units:
        unit_words = len(unit.split())

        # If adding this sentence exceeds chunk_size, save current chunk first
        if current_sentences and (current_word_count + unit_words > chunk_size):
            chunk_str = " ".join(current_sentences).strip()
            chunks.append(chunk_str)

            # Keep ~overlap words from the end of the previous chunk as context
            if overlap > 0:
                prev_words = chunk_str.split()
                overlap_text = " ".join(prev_words[-overlap:])
                current_sentences = [overlap_text]
                current_word_count = len(overlap_text.split())
            else:
                current_sentences = []
                current_word_count = 0

        current_sentences.append(unit)
        current_word_count += unit_words

    # Add the final remaining chunk
    if current_sentences:
        final_chunk = " ".join(current_sentences).strip()
        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


def chunk_documents(
    documents: List[Dict[str, str]],
    chunk_size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
) -> List[Dict[str, object]]:
    """
    Chunk a list of loaded documents and attach file metadata to every chunk.
    """
    all_chunks: List[Dict[str, object]] = []
    for doc in documents:
        filename = doc["filename"]
        pieces = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            all_chunks.append({
                "filename": filename,
                "chunk_id": idx,
                "text": piece,
            })
    return all_chunks


if __name__ == "__main__":
    from ingest import load_documents

    docs, warns = load_documents()
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunk(s) from {len(docs)} document(s).")
    for ch in chunks[:3]:
        print(f"  [{ch['filename']} #{ch['chunk_id']}] {ch['text']}")
