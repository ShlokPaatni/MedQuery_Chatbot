# MedQuery — 3-Minute Live Demo Script

## Preparation (30 seconds before demo)
- Open terminal with `venv` active and `streamlit run app.py` already running in the browser.
- Keep `results.csv` / evaluation screenshot ready in a second tab.

---

## Live Demo Flow (3 Minutes)

### 0:00 – 0:30 | Introduction & Home Screen
- **Say:** *"Good morning. I'm Shlok Anand Paatni (SAP ID 500120644). This is MedQuery, an explainable medical-information RAG chatbot built without LangChain using Sentence-Transformers, FAISS, and Gemini Flash. It answers only from trusted documents in `data/` and never acts as a doctor."*
- **Point out:** Header, sidebar About section, permanent footer (`Information only, not medical advice.`), and the 5 starter buttons.

### 0:30 – 1:15 | Grounded Answer + Explainability + Voice
- **Ask:** `What should you avoid taking together with paracetamol?`
- **Say:** *"Notice the green/orange confidence score computed via cosine similarity, and the short plain-language answer. When I open Sources, MedQuery shows the exact leaflet filename and highlights the single most relevant sentence using `<mark>`."*
- **Click:** `🔊 Listen` and play 2 seconds of audio (`gTTS` in-memory MP3).

### 1:15 – 2:00 | Safety Guardrails (Emergency, No-Diagnosis, Not-in-Docs)
- **Ask 1:** `I have severe chest pain and trouble breathing.`
  - **Say:** *"Emergency keywords trigger `safety.py` BEFORE retrieval—no document search happens, and it calmly directs the user to call `112`."*
- **Ask 2:** `I have a fever and headache. What do I have?`
  - **Say:** *"MedQuery refuses to diagnose, recommends seeing a doctor, and shares only general leaflet facts."*
- **Ask 3:** `What are the side effects of metformin?`
  - **Say:** *"Since metformin isn't in my library, similarity falls below `0.35` and it honestly replies: `I could not find this in the provided documents.`"*

### 2:00 – 2:40 | Document Upload, Rebuild & Dark Mode
- **Action:** Toggle **Dark Mode** in the sidebar, then upload a `.txt`/`.pdf` leaflet.
- **Say:** *"Uploading a trusted leaflet automatically re-chunks and rebuilds the FAISS index—no model retraining needed."*

### 2:40 – 3:00 | Wrap-up & Evaluation
- **Show:** Terminal screenshot or output of `python evaluate.py`.
- **Say:** *"On 20 test queries, we measure retrieval hit rate, refusal accuracy, confidence, and latency. Thank you!"*

---

## Plan B (If Internet or Gemini API Fails During Demo)
1. **Retrieval & Safety Still Work Offline:** Emergency, self-harm, off-topic, and low-confidence checks run **100% locally** with zero API calls—demonstrate those live!
2. **Show Evidence Without LLM:** For an in-scope question, if Gemini times out, MedQuery catches the error cleanly and **still displays the retrieved source passages and highlighted sentences**—point out that graceful degradation!
3. **Backup Proof:** Switch to your saved screenshots (`screenshots/02_normal_answer_with_sources_and_highlight.png` and `screenshots/10_evaluation_summary.png`) and explain the pipeline step by step.
