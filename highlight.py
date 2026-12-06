"""
highlight.py - Finds and highlights the single most relevant sentence inside
each retrieved chunk using HTML <mark> tags.
"""

import html
from typing import Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

from chunk import split_into_sentences


def highlight_best_sentence(
    question: str,
    chunk_text: str,
    model: SentenceTransformer,
) -> Tuple[str, str, float]:
    """
    Split `chunk_text` into sentences, compute cosine similarity against
    `question`, and wrap the highest-scoring sentence in an HTML <mark> tag.

    Returns:
        highlighted_html: Safe HTML string with one highlighted sentence.
        best_sentence:    Plain text of the best-matching sentence.
        best_score:       Cosine similarity score of that sentence (0.0 to 1.0).
    """
    sentences = split_into_sentences(chunk_text)
    if not sentences:
        return html.escape(chunk_text), "", 0.0

    # Embed question and all sentences in the chunk with L2 normalization
    query_vec = model.encode([question.strip()], normalize_embeddings=True, show_progress_bar=False)[0]
    sent_vecs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)

    # Dot product of normalized vectors gives cosine similarity
    similarities = np.dot(sent_vecs, query_vec)
    best_idx = int(np.argmax(similarities))
    best_score = max(0.0, min(1.0, float(similarities[best_idx])))
    best_sentence = sentences[best_idx]

    # Escape HTML first so special characters in PDFs cannot break page layout
    rendered_parts = []
    for idx, sent in enumerate(sentences):
        safe_sent = html.escape(sent)
        if idx == best_idx:
            rendered_parts.append(f'<mark class="mq-highlight">{safe_sent}</mark>')
        else:
            rendered_parts.append(safe_sent)

    highlighted_html = " ".join(rendered_parts)
    return highlighted_html, best_sentence, round(best_score, 4)
