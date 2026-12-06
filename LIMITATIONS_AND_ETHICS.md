# Limitations, Safety & Ethics — MedQuery

## 1. Purpose and Scope
MedQuery is an educational **Generative AI** project demonstrating **Explainable RAG** in healthcare communication. It is an **information lookup assistant**, not a clinical decision-support system or a substitute for a qualified doctor or pharmacist.

## 2. What MedQuery Can and Cannot Do
### Can Do
- Search curated `.txt` and text-based `.pdf` medical leaflets using semantic similarity.
- Summarize relevant passages in plain language.
- Show exact source filenames, cosine confidence scores (`0.0–1.0`), and highlight the best-matching sentence.
- Read answers aloud via text-to-speech (`gTTS`).

### Cannot Do
- Diagnose illnesses from symptoms (`"What do I have?"`).
- Recommend personal drug dosages (`"What dose should I take?"`).
- Handle real-time medical emergencies or mental health crises.
- Read scanned image PDFs without prior OCR (Optical Character Recognition).
- Guarantee completeness outside the documents stored in `data/`.

## 3. Safety Rules & Guardrails
1. **Pre-Retrieval Emergency Intercept (`safety.py`):** Detects emergency terms (chest pain, trouble breathing, stroke signs, severe bleeding, overdose) and directs users to emergency services (`112` in India) or the nearest hospital without searching documents.
2. **Compassionate Self-Harm Intercept:** Detects self-harm/crisis terms and provides calm, supportive helpline information (e.g., Tele-MANAS `14416`).
3. **No Diagnosis & No Personal Dosing:** Explicitly states inability to diagnose or prescribe, directs users to doctors/pharmacists, and limits output to general document facts.
4. **Honest Abstention:** If top similarity falls below `0.35` (`MIN_CONFIDENCE_THRESHOLD`) or the context lacks the answer, the system returns `"I could not find this in the provided documents."`
5. **Prompt-Injection Defense:** Context passages and user questions are fenced as `DATA ONLY` inside `generate.py`.
6. **Permanent Disclaimer:** `"Information only, not medical advice."` remains visible at the bottom of every page.

## 4. Explainability & Responsible AI
In healthcare AI, *black-box* answers are unsafe. MedQuery promotes **Responsible AI** through three pillars:
- **Transparency:** Every answer displays the exact retrieved chunks and filenames.
- **Verifiability:** `highlight.py` marks the exact sentence that best supports the user's question so the reader can verify the claim in seconds.
- **Calibrated Confidence:** Color-coded badges (Green `>= 0.65`, Orange `>= 0.45`, Red `< 0.45`) warn users when evidence is weak.

## 5. Privacy & Data-Source Licensing
- **Privacy:** User queries are not stored in a database; chat history lives only in the active browser session (`st.session_state`). Uploaded documents stay inside `data/`. Only the retrieved context + question are sent to the Gemini API (users should never enter personally identifiable health records).
- **Licensing:** Only public, openly licensed, or explicitly permitted health leaflets should be added to `data/` and documented in `SOURCES.md`.

## 6. Future Work
- Add OCR support (`pytesseract`) for scanned medical PDFs.
- Support multilingual Indian languages for answers and `gTTS` audio.
- Add automated citation inline markers (`[Source 1]`) verified sentence-by-sentence.
