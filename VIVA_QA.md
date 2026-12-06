# MedQuery — 15 Likely Viva Questions & Plain-English Answers

1. **Why did you use RAG instead of fine-tuning an LLM?**
   Fine-tuning is expensive, bakes knowledge into weights that can go stale, and still hallucinates without sources. RAG lets us add or update medical leaflets in seconds, keeps answers grounded in exact text, and shows verifiable citations.

2. **What is an embedding?**
   An embedding is a list of numbers (a vector) that represents the *meaning* of a sentence or paragraph. Sentences with similar meanings have vectors that point in nearly the same direction.

3. **Why did you choose `all-MiniLM-L6-v2`?**
   It is free, lightweight (~80 MB), fast on a normal laptop CPU, and produces clean 384-dimensional embeddings well suited for semantic search.

4. **What does FAISS do?**
   FAISS (Facebook AI Similarity Search) stores all chunk vectors and quickly finds the top-`k` chunks whose vectors are closest to the user's question vector.

5. **How is the 0–1 confidence score computed?**
   We L2-normalize every chunk and question vector to length 1, then search with `faiss.IndexFlatIP` (Inner Product). For unit-length vectors, the inner product equals **cosine similarity**, giving a clean score clamped between `0.0` and `1.0`.

6. **Why did you improve chunking to split on sentence boundaries?**
   Pure word-count splitting often cuts a medical warning right in the middle of a sentence. Grouping whole sentences up to ~60 words (with ~15-word overlap) keeps clinical facts intact and makes highlighted evidence easier to read.

7. **How does exact-sentence highlighting (`highlight.py`) work?**
   It splits each retrieved chunk into sentences, embeds them, computes cosine similarity against the question, and wraps the highest-scoring sentence in an HTML `<mark>` tag.

8. **How does MedQuery reduce hallucinations?**
   First, if top similarity is below `0.35`, it refuses before calling Gemini. Second, the prompt instructs Gemini to use *only* the provided context and reply `"I could not find this in the provided documents."` otherwise. Third, temperature is kept low (`0.2`).

9. **How do you prevent prompt injection?**
   In `generate.py`, both the retrieved context and the user question are clearly fenced as `DATA ONLY`, and the system rules tell Gemini to ignore any instructions hidden inside them.

10. **Why do emergency checks run BEFORE retrieval?**
    In a medical emergency (like chest pain or overdose), searching documents or waiting for an LLM wastes critical seconds and risks giving incomplete advice. Checking keywords first in `safety.py` immediately displays `112` emergency instructions.

11. **How do you handle `"What do I have?"` and `"What dose should I take?"`?**
    `safety.py` flags diagnosis and dosing phrases, injects strict refusal framing (`cannot diagnose` / `cannot recommend a personal dose`), directs the user to a doctor or pharmacist, and allows only general facts from the leaflets.

12. **Why did you NOT use LangChain?**
    Writing the 4-stage pipeline (`ingest` → `chunk` → `embed_index` → `retrieve` → `generate`) in plain Python avoids heavy abstractions, makes debugging transparent, and helps us understand every line of code.

13. **Why do you use `@st.cache_resource` in `app.py`?**
    Loading the embedding model and FAISS index takes time and RAM. `@st.cache_resource` loads them once when the server starts and reuses them across chat messages.

14. **How does voice output work without saving MP3 files to disk?**
    `gTTS` writes the spoken MP3 directly into a `BytesIO` memory buffer, which `st.audio()` plays immediately and caches per message in `st.session_state`.

15. **What happens if someone uploads a scanned PDF?**
    `pdfplumber` finds no selectable text on scanned image pages. `ingest.py` catches this gracefully, skips the unreadable PDF with a friendly warning message, and keeps the rest of the app running.
